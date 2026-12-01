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
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/arith/const_fold.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/transforms/utils/window_externalization.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {

using transform_utils::FlattenToStmts;

namespace {

using window_externalization::BuildOutParamReturnMappings;
using window_externalization::GetCallFuncName;
using window_externalization::OutParamReturnMapping;

/// Find a function by name in a program.
FunctionPtr FindFunction(const ProgramPtr& program, const std::string& name) {
  for (const auto& [gvar, func] : program->functions_) {
    if (func->name_ == name) return func;
  }
  return nullptr;
}

/// Preserve assignment symmetry when input/output stride refinement rewrites
/// a value. Tuple and projection constructors infer their types from operands;
/// remapping the LHS makes subsequent uses follow those refined types too.
AssignStmtPtr RetypeStrideRefinedAssignment(const AssignStmtPtr& original, const AssignStmtPtr& rewritten,
                                            std::unordered_map<const Var*, VarPtr>& remap) {
  const auto& value_type = rewritten->value_->GetType();
  if (rewritten->value_.get() == original->value_.get() ||
      structural_equal(rewritten->var_->GetType(), value_type) ||
      !structural_equal(original->var_->GetType(), original->value_->GetType())) {
    return rewritten;
  }
  auto fresh = std::make_shared<Var>(original->var_->name_hint_, value_type, original->var_->span_);
  remap[original->var_.get()] = fresh;
  auto assign = MutableCopy(rewritten);
  assign->var_ = fresh;
  return assign;
}

// ============================================================================
// Pattern 1: IterArgReuseOptimizer
//
// Detects when a tensor.create for an InCore Out param is inside a
// ForStmt/WhileStmt loop where the InCore result feeds back as an iter-arg,
// and the corresponding In param receives the iter-arg value.
//
// Optimization: remove the tensor.create, remove the Out param from the InCore
// function, promote the In param to InOut, redirect tile.store to the In param.
// ============================================================================

class IterArgReuseOptimizer {
 public:
  ProgramPtr Run(const ProgramPtr& program, const std::unordered_set<std::string>& incore_names) {
    auto reuse_results = Analyze(program, incore_names);
    if (reuse_results.empty()) return program;

    // Rewrite InCore functions
    std::unordered_map<std::string, FunctionPtr> rewritten_incores;
    for (auto& [fname, reuse] : reuse_results) {
      auto func = FindFunction(program, fname);
      if (!func) continue;
      rewritten_incores[fname] = RewriteIncore(func, reuse.merges);
    }

    // Build the new function list
    std::vector<FunctionPtr> new_functions;
    for (const auto& [gvar, func] : program->functions_) {
      if (rewritten_incores.count(func->name_)) {
        new_functions.push_back(rewritten_incores[func->name_]);
      } else if (!incore_names.count(func->name_)) {
        // Orchestration function: rewrite call sites
        DeadCreateScanner scanner(reuse_results);
        scanner.VisitStmt(func->body_);

        CallSiteRewriter rewriter(reuse_results, rewritten_incores, scanner.dead_creates());
        auto new_body = rewriter.VisitStmt(func->body_);
        if (new_body.get() != func->body_.get()) {
          auto new_func = MutableCopy(func);
          new_func->body_ = new_body;
          new_functions.push_back(new_func);
        } else {
          new_functions.push_back(func);
        }
      } else {
        new_functions.push_back(func);
      }
    }

    return std::make_shared<Program>(new_functions, program->name_, program->span_);
  }

 private:
  /// A single Out->In merge for an InCore function.
  struct OutToInMerge {
    size_t out_param_index;
    size_t in_param_index;
  };

  /// Per-InCore-function analysis result.
  struct AnalysisResult {
    std::string func_name;
    std::vector<OutToInMerge> merges;
  };

  // -- Analysis: IRVisitor that finds ForStmt/WhileStmt with iter-arg reuse --

  class LoopAnalyzer : public IRVisitor {
   public:
    LoopAnalyzer(const ProgramPtr& program, const std::unordered_set<std::string>& incore_names,
                 const std::unordered_map<std::string, std::vector<OutParamReturnMapping>>& out_mappings)
        : program_(program), incore_names_(incore_names), out_mappings_(out_mappings) {}

    const std::unordered_map<std::string, AnalysisResult>& results() const { return results_; }

   protected:
    void VisitStmt_(const ForStmtPtr& op) override {
      IRVisitor::VisitStmt_(op);  // Recurse into body first
      if (!op->iter_args_.empty()) {
        AnalyzeLoop(op->iter_args_, op->body_);
      }
    }

    void VisitStmt_(const WhileStmtPtr& op) override {
      IRVisitor::VisitStmt_(op);
      if (!op->iter_args_.empty()) {
        AnalyzeLoop(op->iter_args_, op->body_);
      }
    }

   private:
    void AnalyzeLoop(const std::vector<IterArgPtr>& iter_args, const StmtPtr& body) {
      auto loop_body_stmts = FlattenToStmts(body);

      // Collect tensor.create vars and InCore call assignments
      std::unordered_set<const Var*> tensor_create_vars;
      std::vector<AssignStmtPtr> incore_calls;

      for (const auto& stmt : loop_body_stmts) {
        auto assign = As<AssignStmt>(stmt);
        if (!assign) continue;
        auto call = As<Call>(assign->value_);
        if (!call) continue;

        if (!std::dynamic_pointer_cast<const GlobalVar>(call->op_) && IsOp(call, "tensor.create")) {
          tensor_create_vars.insert(assign->var_.get());
        } else {
          auto fname = GetCallFuncName(call);
          if (incore_names_.count(fname)) {
            incore_calls.push_back(assign);
          }
        }
      }

      // Find yield statement
      auto yield = transform_utils::FindYieldStmt(body);
      if (!yield) return;

      // Build tuple extract map: call_result_var -> {tuple_index -> dest_var}
      std::unordered_map<const Var*, std::unordered_map<size_t, const Var*>> tuple_extracts;
      for (const auto& stmt : loop_body_stmts) {
        auto assign = As<AssignStmt>(stmt);
        if (!assign) continue;
        auto tgi = As<TupleGetItemExpr>(assign->value_);
        if (!tgi) continue;
        if (auto src_var = As<Var>(tgi->tuple_)) {
          tuple_extracts[src_var.get()][static_cast<size_t>(tgi->index_)] = assign->var_.get();
        }
      }

      // Analyze each InCore call
      for (const auto& call_assign : incore_calls) {
        auto call = As<Call>(call_assign->value_);
        auto fname = GetCallFuncName(call);
        auto mapping_it = out_mappings_.find(fname);
        if (mapping_it == out_mappings_.end()) continue;
        const auto& out_param_mappings = mapping_it->second;

        auto incore_func = FindFunction(program_, fname);
        if (!incore_func) continue;

        AnalysisResult reuse_result;
        reuse_result.func_name = fname;

        for (const auto& opm : out_param_mappings) {
          if (opm.param_index >= call->args_.size()) continue;
          auto out_arg_var = As<Var>(call->args_[opm.param_index]);
          if (!out_arg_var || !tensor_create_vars.count(out_arg_var.get())) continue;

          // Trace return[ret_i] -> yield[y_i]
          size_t yield_index = SIZE_MAX;

          if (out_param_mappings.size() == 1 && incore_func->return_types_.size() == 1) {
            for (size_t yi = 0; yi < yield->value_.size(); ++yi) {
              auto yv = As<Var>(yield->value_[yi]);
              if (yv && yv.get() == call_assign->var_.get()) {
                yield_index = yi;
                break;
              }
            }
          } else {
            auto extract_it = tuple_extracts.find(call_assign->var_.get());
            if (extract_it != tuple_extracts.end()) {
              auto ret_it = extract_it->second.find(opm.return_index);
              if (ret_it != extract_it->second.end()) {
                for (size_t yi = 0; yi < yield->value_.size(); ++yi) {
                  auto yv = As<Var>(yield->value_[yi]);
                  if (yv && yv.get() == ret_it->second) {
                    yield_index = yi;
                    break;
                  }
                }
              }
            }
          }
          if (yield_index == SIZE_MAX) continue;

          // Check iter_arg[yield_index] maps to an In param of the same call
          if (yield_index >= iter_args.size()) continue;
          const auto* iter_arg_ptr = iter_args[yield_index].get();

          for (size_t arg_i = 0; arg_i < call->args_.size(); ++arg_i) {
            const Var* raw_ptr = nullptr;
            if (auto var = As<Var>(call->args_[arg_i])) {
              raw_ptr = var.get();
            } else if (auto ia = As<IterArg>(call->args_[arg_i])) {
              raw_ptr = ia.get();
            }
            if (raw_ptr != iter_arg_ptr) continue;

            if (arg_i < incore_func->param_directions_.size() &&
                incore_func->param_directions_[arg_i] == ParamDirection::In) {
              reuse_result.merges.push_back({opm.param_index, arg_i});
            }
            break;
          }
        }

        if (!reuse_result.merges.empty()) {
          if (results_.find(fname) == results_.end()) {
            results_[fname] = std::move(reuse_result);
          }
        }
      }
    }

    const ProgramPtr& program_;
    const std::unordered_set<std::string>& incore_names_;
    const std::unordered_map<std::string, std::vector<OutParamReturnMapping>>& out_mappings_;
    std::unordered_map<std::string, AnalysisResult> results_;
  };

  // -- Analysis: InCore internal In↔Out param pairings ----------------------
  //
  // A callee's In param and Out param are aliasing-compatible when the callee
  // reads the In fully via `tile.load` and writes the Out fully via `tile.store`
  // of a value that flows through at least one loop iter_arg chain starting
  // from that tile.load. The loop hop is what signals the In/Out are meant to
  // share storage (an accumulator); a plain load→store pair does not.

  /// Check that a tile.load call reads the full tensor — all offsets zero and
  /// both `shapes` and `valid_shape` match the tensor shape dimension-by-
  /// dimension. `valid_shape` differs from `shapes` for masked/padded loads,
  /// which must NOT be treated as full loads.
  static bool IsFullTensorLoad(const CallPtr& load_call, const TensorTypePtr& tensor_type) {
    if (!load_call || load_call->args_.size() < 4 || !tensor_type) return false;
    auto offsets = As<MakeTuple>(load_call->args_[1]);
    auto load_shape = As<MakeTuple>(load_call->args_[2]);
    auto valid_shape = As<MakeTuple>(load_call->args_[3]);
    if (!offsets || !load_shape || !valid_shape) return false;
    const size_t ndim = tensor_type->shape_.size();
    if (offsets->elements_.size() != ndim || load_shape->elements_.size() != ndim ||
        valid_shape->elements_.size() != ndim) {
      return false;
    }
    for (size_t i = 0; i < ndim; ++i) {
      auto want = std::dynamic_pointer_cast<const ConstInt>(tensor_type->shape_[i]);
      auto got_load = std::dynamic_pointer_cast<const ConstInt>(load_shape->elements_[i]);
      auto got_valid = std::dynamic_pointer_cast<const ConstInt>(valid_shape->elements_[i]);
      if (!want || !got_load || !got_valid) return false;
      if (want->value_ != got_load->value_ || want->value_ != got_valid->value_) return false;
      if (!IsConstValue(offsets->elements_[i], 0)) return false;
    }
    return true;
  }

  /// Compare two TensorTypes for compatible constant shape + dtype.
  static bool TensorTypesMatch(const TypePtr& a, const TypePtr& b) {
    auto ta = As<TensorType>(a);
    auto tb = As<TensorType>(b);
    if (!ta || !tb || ta->dtype_ != tb->dtype_) return false;
    if (ta->shape_.size() != tb->shape_.size()) return false;
    for (size_t i = 0; i < ta->shape_.size(); ++i) {
      auto ca = std::dynamic_pointer_cast<const ConstInt>(ta->shape_[i]);
      auto cb = std::dynamic_pointer_cast<const ConstInt>(tb->shape_[i]);
      if (!ca || !cb || ca->value_ != cb->value_) return false;
    }
    return true;
  }

  /// Walk body collecting: AssignStmt var_def map, ForStmt/WhileStmt
  /// return_var → iter_arg init value map, and the top-level ReturnStmt.
  class IterChainCollector : public IRVisitor {
   public:
    std::unordered_map<const Var*, AssignStmtPtr> var_def;
    std::unordered_map<const Var*, ExprPtr> return_var_to_init;
    ReturnStmtPtr return_stmt;

   protected:
    void VisitStmt_(const AssignStmtPtr& op) override {
      var_def[op->var_.get()] = op;
      IRVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const ReturnStmtPtr& op) override {
      if (!return_stmt) return_stmt = op;
      IRVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const ForStmtPtr& op) override {
      for (size_t i = 0; i < op->return_vars_.size() && i < op->iter_args_.size(); ++i) {
        return_var_to_init[op->return_vars_[i].get()] = op->iter_args_[i]->initValue_;
      }
      IRVisitor::VisitStmt_(op);
    }
    void VisitStmt_(const WhileStmtPtr& op) override {
      for (size_t i = 0; i < op->return_vars_.size() && i < op->iter_args_.size(); ++i) {
        return_var_to_init[op->return_vars_[i].get()] = op->iter_args_[i]->initValue_;
      }
      IRVisitor::VisitStmt_(op);
    }
  };

  /// For each Out param, trace `tile.store` source back through loop iter_arg
  /// chains to a `tile.load` of an In param. Returns (in_idx, out_idx) pairs
  /// where the chain exists, types match, and the load covers the full tensor.
  static std::vector<std::pair<size_t, size_t>> BuildInOutParamPairings(const FunctionPtr& func) {
    std::vector<std::pair<size_t, size_t>> pairings;

    std::unordered_map<const Var*, size_t> in_param_idx;
    for (size_t i = 0; i < func->params_.size() && i < func->param_directions_.size(); ++i) {
      if (func->param_directions_[i] != ParamDirection::In) continue;
      if (!As<TensorType>(func->params_[i]->GetType())) continue;
      in_param_idx[func->params_[i].get()] = i;
    }
    auto out_mappings = BuildOutParamReturnMappings(func);
    if (in_param_idx.empty() || out_mappings.empty()) return pairings;

    IterChainCollector collector;
    collector.VisitStmt(func->body_);
    if (!collector.return_stmt) return pairings;

    std::unordered_set<size_t> used_in_indices;
    for (const auto& opm : out_mappings) {
      if (opm.return_index >= collector.return_stmt->value_.size()) continue;
      auto ret_var = As<Var>(collector.return_stmt->value_[opm.return_index]);
      if (!ret_var) continue;
      auto ret_def = collector.var_def.find(ret_var.get());
      if (ret_def == collector.var_def.end()) continue;
      auto store_call = As<Call>(ret_def->second->value_);
      if (!store_call || !IsOp(store_call, "tile.store") || store_call->args_.empty()) continue;

      // Trace backward through iter_arg chains. Require at least one loop hop:
      // a bare tile.load → tile.store without an accumulator has no semantic
      // indication that In and Out were intended to alias.
      const Var* current = nullptr;
      if (auto src_var = As<Var>(store_call->args_[0])) current = src_var.get();
      int loop_hops = 0;
      for (int hops = 0; hops < 16 && current; ++hops) {
        auto it = collector.return_var_to_init.find(current);
        if (it == collector.return_var_to_init.end()) break;
        auto init_var = As<Var>(it->second);
        if (!init_var) {
          current = nullptr;
          break;
        }
        current = init_var.get();
        ++loop_hops;
      }
      if (!current || loop_hops == 0) continue;

      auto load_def = collector.var_def.find(current);
      if (load_def == collector.var_def.end()) continue;
      auto load_call = As<Call>(load_def->second->value_);
      if (!load_call || !IsOp(load_call, "tile.load") || load_call->args_.empty()) continue;
      auto load_src = As<Var>(load_call->args_[0]);
      if (!load_src) continue;
      auto in_it = in_param_idx.find(load_src.get());
      if (in_it == in_param_idx.end()) continue;

      auto tensor_type = As<TensorType>(func->params_[in_it->second]->GetType());
      if (!TensorTypesMatch(tensor_type, opm.param_var->GetType())) continue;
      if (!IsFullTensorLoad(load_call, tensor_type)) continue;

      if (!used_in_indices.insert(in_it->second).second) continue;
      pairings.emplace_back(in_it->second, opm.param_index);
    }
    return pairings;
  }

  // -- Analysis: standalone (non-looped) InCore calls whose In/Out can merge -

  /// One-shot visitor that collects everything the standalone analyzer needs
  /// from an orchestration function body: per-Var use counts, the set of Vars
  /// assigned by `tensor.create`, and the expression AST of each AssignStmt.
  /// Keeping it all in a single walk keeps per-function analysis O(N).
  ///
  /// Counts exclude definitional occurrences (AssignStmt LHS, loop_var,
  /// return_vars, iter_arg self-refs) so `use_count[v]` is the number of
  /// real reads of `v` in expressions.
  class FunctionBodyIndex : public IRVisitor {
   public:
    std::unordered_map<const Var*, size_t> use_count;
    std::unordered_set<const Var*> local_creates;

   protected:
    void VisitExpr_(const VarPtr& op) override { ++use_count[op.get()]; }
    void VisitExpr_(const IterArgPtr& op) override { ++use_count[op.get()]; }

    void VisitStmt_(const AssignStmtPtr& op) override {
      // Skip LHS (a def); visit only the RHS value.
      VisitExpr(op->value_);
      if (auto call = As<Call>(op->value_);
          call && !std::dynamic_pointer_cast<const GlobalVar>(call->op_) && IsOp(call, "tensor.create")) {
        local_creates.insert(op->var_.get());
      }
    }

    void VisitStmt_(const ForStmtPtr& op) override {
      VisitExpr(op->start_);
      VisitExpr(op->stop_);
      VisitExpr(op->step_);
      for (const auto& ia : op->iter_args_) {
        if (ia->initValue_) VisitExpr(ia->initValue_);
      }
      VisitStmt(op->body_);
    }

    void VisitStmt_(const WhileStmtPtr& op) override {
      VisitExpr(op->condition_);
      for (const auto& ia : op->iter_args_) {
        if (ia->initValue_) VisitExpr(ia->initValue_);
      }
      VisitStmt(op->body_);
    }
  };

  /// Count references to `target` within a single expression tree.
  static size_t CountVarRefs(const ExprPtr& expr, const Var* target) {
    class Counter : public IRVisitor {
     public:
      const Var* target;
      size_t count = 0;
      void VisitExpr_(const VarPtr& op) override {
        if (op.get() == target) ++count;
      }
      void VisitExpr_(const IterArgPtr& op) override {
        if (op.get() == target) ++count;
      }
    } c;
    c.target = target;
    c.VisitExpr(expr);
    return c.count;
  }

  /// Record of a standalone InCore call site. Owns references to the call's
  /// orchestration-function context so that we can test each candidate merge
  /// against every call site of the same callee before recording it.
  struct StandaloneCallSite {
    const FunctionBodyIndex* body_index;
    AssignStmtPtr assign_stmt;
    CallPtr call;
  };

  /// Collects standalone InCore calls (those outside any iter-arg-carrying
  /// loop) in an orchestration function body, keyed by callee name.
  class StandaloneCallCollector : public IRVisitor {
   public:
    StandaloneCallCollector(const std::unordered_set<std::string>& incore_names,
                            const FunctionBodyIndex& body_index,
                            std::unordered_map<std::string, std::vector<StandaloneCallSite>>& out)
        : incore_names_(incore_names), body_index_(body_index), out_(out) {}

   protected:
    void VisitStmt_(const ForStmtPtr& op) override {
      bool prev = inside_iter_loop_;
      if (!op->iter_args_.empty()) inside_iter_loop_ = true;
      IRVisitor::VisitStmt_(op);
      inside_iter_loop_ = prev;
    }
    void VisitStmt_(const WhileStmtPtr& op) override {
      bool prev = inside_iter_loop_;
      if (!op->iter_args_.empty()) inside_iter_loop_ = true;
      IRVisitor::VisitStmt_(op);
      inside_iter_loop_ = prev;
    }
    void VisitStmt_(const AssignStmtPtr& op) override {
      if (!inside_iter_loop_) {
        if (auto call = As<Call>(op->value_)) {
          auto fname = GetCallFuncName(call);
          if (!fname.empty() && incore_names_.count(fname)) {
            out_[fname].push_back({&body_index_, op, call});
          }
        }
      }
      IRVisitor::VisitStmt_(op);
    }

   private:
    const std::unordered_set<std::string>& incore_names_;
    const FunctionBodyIndex& body_index_;
    std::unordered_map<std::string, std::vector<StandaloneCallSite>>& out_;
    bool inside_iter_loop_ = false;
  };

  /// Check whether a (in_idx, out_idx) pairing is safe to apply at `site`:
  /// the Out arg is a locally-allocated `tensor.create`, and the In arg's
  /// sole use in the enclosing orch function is this call.
  static bool IsPairingSafeAtCallSite(const StandaloneCallSite& site, size_t in_idx, size_t out_idx) {
    const auto& call = site.call;
    if (out_idx >= call->args_.size() || in_idx >= call->args_.size()) return false;
    auto out_var = As<Var>(call->args_[out_idx]);
    auto in_var = As<Var>(call->args_[in_idx]);
    if (!out_var || !in_var) return false;
    if (!site.body_index->local_creates.count(out_var.get())) return false;

    auto use_it = site.body_index->use_count.find(in_var.get());
    size_t total_refs = use_it == site.body_index->use_count.end() ? 0 : use_it->second;
    size_t self_refs = CountVarRefs(site.assign_stmt->value_, in_var.get());
    return total_refs == self_refs;
  }

  /// Analyze orchestration functions for iter-arg reuse opportunities.
  std::unordered_map<std::string, AnalysisResult> Analyze(
      const ProgramPtr& program, const std::unordered_set<std::string>& incore_names) {
    std::unordered_map<std::string, std::vector<OutParamReturnMapping>> out_mappings;
    std::unordered_map<std::string, std::vector<std::pair<size_t, size_t>>> in_out_pairings;
    for (const auto& [gvar, func] : program->functions_) {
      if (!incore_names.count(func->name_)) continue;
      out_mappings[func->name_] = BuildOutParamReturnMappings(func);
      in_out_pairings[func->name_] = BuildInOutParamPairings(func);
    }

    LoopAnalyzer analyzer(program, incore_names, out_mappings);
    for (const auto& [gvar, func] : program->functions_) {
      if (incore_names.count(func->name_)) continue;
      analyzer.VisitStmt(func->body_);
    }
    auto results = analyzer.results();

    // Collect all standalone call sites (preserving body_index references per
    // orchestration function).
    std::vector<FunctionBodyIndex> body_indices;
    body_indices.reserve(program->functions_.size());
    std::unordered_map<std::string, std::vector<StandaloneCallSite>> standalone_sites;
    for (const auto& [gvar, func] : program->functions_) {
      if (incore_names.count(func->name_)) continue;
      body_indices.emplace_back();
      auto& body_index = body_indices.back();
      body_index.VisitStmt(func->body_);
      StandaloneCallCollector collector(incore_names, body_index, standalone_sites);
      collector.VisitStmt(func->body_);
    }

    // For each callee with standalone call sites, only record a merge if
    // EVERY standalone call site satisfies the pairing's safety preconditions.
    // Caller-dependent safety cannot be cached per-callee otherwise: the
    // rewrite applies globally to every call of that function.
    for (const auto& [fname, sites] : standalone_sites) {
      if (results.count(fname)) continue;  // LoopAnalyzer already handled
      auto pair_it = in_out_pairings.find(fname);
      if (pair_it == in_out_pairings.end() || pair_it->second.empty()) continue;

      AnalysisResult partial;
      partial.func_name = fname;
      std::unordered_set<size_t> seen_out;
      std::unordered_set<size_t> seen_in;

      for (const auto& [in_idx, out_idx] : pair_it->second) {
        bool all_safe = true;
        for (const auto& site : sites) {
          if (!IsPairingSafeAtCallSite(site, in_idx, out_idx)) {
            all_safe = false;
            break;
          }
        }
        if (!all_safe) continue;
        if (!seen_out.insert(out_idx).second) continue;
        if (!seen_in.insert(in_idx).second) continue;
        partial.merges.push_back({out_idx, in_idx});
      }

      if (!partial.merges.empty()) results[fname] = std::move(partial);
    }
    return results;
  }

  // -- Pre-scan: IRVisitor that identifies dead tensor.create vars -----------

  class DeadCreateScanner : public IRVisitor {
   public:
    explicit DeadCreateScanner(const std::unordered_map<std::string, AnalysisResult>& reuse_results)
        : reuse_results_(reuse_results) {}

    const std::unordered_set<const Var*>& dead_creates() const { return dead_creates_; }

   protected:
    void VisitStmt_(const AssignStmtPtr& op) override {
      auto call = As<Call>(op->value_);
      if (!call) return;
      auto fname = GetCallFuncName(call);
      auto reuse_it = reuse_results_.find(fname);
      if (reuse_it == reuse_results_.end()) return;
      for (const auto& merge : reuse_it->second.merges) {
        if (merge.out_param_index < call->args_.size()) {
          if (auto create_var = As<Var>(call->args_[merge.out_param_index])) {
            dead_creates_.insert(create_var.get());
          }
        }
      }
    }

   private:
    const std::unordered_map<std::string, AnalysisResult>& reuse_results_;
    std::unordered_set<const Var*> dead_creates_;
  };

  // -- Mutation: IRMutator that substitutes Var references --------------------

  class VarSubstitutionMutator : public IRMutator {
   public:
    void AddSubstitution(const Var* old_ptr, const VarPtr& new_var) { subs_[old_ptr] = new_var; }

   protected:
    ExprPtr VisitExpr_(const VarPtr& op) override {
      auto it = subs_.find(op.get());
      if (it != subs_.end()) return it->second;
      return op;
    }

   private:
    std::unordered_map<const Var*, VarPtr> subs_;
  };

  /// Rewrite an InCore function to merge Out params into In params.
  FunctionPtr RewriteIncore(const FunctionPtr& func, const std::vector<OutToInMerge>& merges) {
    std::unordered_set<size_t> out_indices_to_remove;
    VarSubstitutionMutator mutator;
    std::unordered_set<size_t> in_indices_to_promote;

    for (const auto& merge : merges) {
      out_indices_to_remove.insert(merge.out_param_index);
      in_indices_to_promote.insert(merge.in_param_index);
      mutator.AddSubstitution(func->params_[merge.out_param_index].get(),
                              func->params_[merge.in_param_index]);
    }

    std::vector<VarPtr> new_params;
    std::vector<ParamDirection> new_directions;
    for (size_t i = 0; i < func->params_.size(); ++i) {
      if (out_indices_to_remove.count(i)) continue;
      new_params.push_back(func->params_[i]);
      if (in_indices_to_promote.count(i)) {
        new_directions.push_back(ParamDirection::InOut);
      } else {
        new_directions.push_back(i < func->param_directions_.size() ? func->param_directions_[i]
                                                                    : ParamDirection::In);
      }
    }

    auto new_body = mutator.VisitStmt(func->body_);

    return std::make_shared<Function>(func->name_, new_params, new_directions, func->return_types_, new_body,
                                      func->span_, func->func_type_, func->level_, func->role_, func->attrs_,
                                      func->requires_runtime_binding_, func->ir_stage_);
  }

  // -- Mutation: IRMutator that rewrites orch call sites ---------------------

  class CallSiteRewriter : public IRMutator {
   public:
    CallSiteRewriter(const std::unordered_map<std::string, AnalysisResult>& reuse_results,
                     const std::unordered_map<std::string, FunctionPtr>& rewritten_funcs,
                     const std::unordered_set<const Var*>& dead_creates)
        : reuse_results_(reuse_results), rewritten_funcs_(rewritten_funcs), dead_creates_(dead_creates) {}

   protected:
    StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
      auto call = As<Call>(op->value_);
      if (!call) return IRMutator::VisitStmt_(op);

      // Remove dead tensor.create
      if (!std::dynamic_pointer_cast<const GlobalVar>(call->op_) && IsOp(call, "tensor.create")) {
        if (dead_creates_.count(op->var_.get())) {
          return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, op->span_);
        }
        return IRMutator::VisitStmt_(op);
      }

      // Rewrite calls to rewritten InCore functions
      auto fname = GetCallFuncName(call);
      auto reuse_it = reuse_results_.find(fname);
      if (reuse_it == reuse_results_.end()) return IRMutator::VisitStmt_(op);

      auto func_it = rewritten_funcs_.find(fname);
      if (func_it == rewritten_funcs_.end()) return IRMutator::VisitStmt_(op);

      const auto& merges = reuse_it->second.merges;
      const auto& new_func = func_it->second;

      std::unordered_set<size_t> remove_indices;
      for (const auto& merge : merges) {
        remove_indices.insert(merge.out_param_index);
      }

      std::vector<ExprPtr> new_args;
      for (size_t i = 0; i < call->args_.size(); ++i) {
        if (remove_indices.count(i)) continue;
        new_args.push_back(VisitExpr(call->args_[i]));
      }

      TypePtr new_return_type;
      if (new_func->return_types_.empty()) {
        new_return_type = nullptr;
      } else if (new_func->return_types_.size() == 1) {
        new_return_type = new_func->return_types_[0];
      } else {
        new_return_type = std::make_shared<TupleType>(new_func->return_types_);
      }

      // Preserve attrs_ (e.g. kAttrDumpVars) through the arg-subset rewrite —
      // mirrors the base IRMutator. Only a merged Out param is removed; any
      // dump/dep Var the tag references is a surviving In arg, so a verbatim
      // attr copy stays valid. Fall back to UnknownType for a void-return callee
      // so the rewritten Call's type_ matches the prior 4-arg ctor path.
      auto new_call =
          std::make_shared<Call>(call->op_, new_args, call->kwargs_, call->attrs_,
                                 new_return_type ? new_return_type : GetUnknownType(), call->span_);

      auto new_var = std::make_shared<Var>(op->var_->name_hint_, new_return_type, op->var_->span_);
      var_remap_[op->var_.get()] = new_var;
      auto result = MutableCopy(op);
      result->var_ = new_var;
      result->value_ = new_call;
      return result;
    }

    ExprPtr VisitExpr_(const VarPtr& op) override {
      auto it = var_remap_.find(op.get());
      if (it != var_remap_.end()) return it->second;
      return op;
    }

   private:
    const std::unordered_map<std::string, AnalysisResult>& reuse_results_;
    const std::unordered_map<std::string, FunctionPtr>& rewritten_funcs_;
    std::unordered_set<const Var*> dead_creates_;
    std::unordered_map<const Var*, VarPtr> var_remap_;
  };
};

// ============================================================================
// Pattern 2: AssembleParentStridesOptimizer
//
// Trace each call result to its assemble destination. A standalone result
// uses its own packed allocation. Both paths constrain the same kernel ABI.
// ============================================================================

// Physical pitches may be algebraically equal without being the same IR expression.
// This proof is intentionally separate from equality of IR types in the rewriter.
bool ExtentsEqual(const ExprPtr& a, const ExprPtr& b) {
  return a && b && (AreExprsEqual(a, b) || ProveValidExtentEqual(a, b) == ProofResult::kTrue);
}

bool ExtentVectorsEqual(const std::vector<ExprPtr>& a, const std::vector<ExprPtr>& b) {
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), ExtentsEqual);
}

ConstIntPtr FoldExtentBinary(const BinaryExprPtr& binary, const ConstIntPtr& lhs, const ConstIntPtr& rhs) {
  if (!lhs || !rhs) return nullptr;
  const auto kind = binary->GetKind();
  const auto dtype = GetScalarDtype(binary);
  if (kind != ObjectKind::Add && kind != ObjectKind::Sub && kind != ObjectKind::Mul &&
      kind != ObjectKind::FloorDiv) {
    return nullptr;
  }
  if (!arith::detail::FloorDivModOperandsFitDtype(lhs, rhs, dtype)) return nullptr;
  if (kind == ObjectKind::FloorDiv &&
      (rhs->value_ == 0 || (lhs->value_ == std::numeric_limits<int64_t>::min() && rhs->value_ == -1) ||
       lhs->value_ % rhs->value_ != 0)) {
    return nullptr;
  }
  auto result = As<ConstInt>(arith::TryConstFoldBinary(kind, lhs, rhs, dtype));
  return result && arith::detail::ConstIntFitsDtype(result->value_, dtype) ? result : nullptr;
}

ExprPtr FoldExtent(const ExprPtr& expr) {
  if (auto binary = As<BinaryExpr>(expr)) {
    auto result = FoldExtentBinary(binary, As<ConstInt>(FoldExtent(binary->left_)),
                                   As<ConstInt>(FoldExtent(binary->right_)));
    if (result) return result;
  }
  return expr;
}

struct OutputLayout {
  std::vector<ExprPtr> strides;
  TensorLayout layout;
  bool packed;
  bool consistent = true;
};

// Orchestration joins can acquire more producers after their first use (a
// loop backedge or a later helper caller). Record edges while resolving values,
// then push each destination's layout backwards to the actual dispatch sites.
class OutputDestinations {
 public:
  size_t Seed(size_t source) {
    const auto id = nodes_.size();
    nodes_.emplace_back();
    AddSource(id, source);
    return id;
  }

  void AddSource(size_t node, size_t source) {
    if (node && source && node != source) nodes_[node].sources.push_back(source);
  }

  size_t Register(const Expr* dispatch, size_t ret) {
    auto [entry, inserted] = calls_[dispatch].try_emplace(ret, 0);
    if (inserted) entry->second = Seed(0);
    return entry->second;
  }

  size_t Forward(const Expr* dispatch, size_t ret, size_t source) {
    if (!source) return 0;
    const auto id = Register(dispatch, ret);
    if (nodes_[id].sources.empty()) forwarded_.push_back(id);
    if (nodes_[id].sources.empty() || nodes_[id].sources.back() != source) AddSource(id, source);
    return id;
  }

  // A value is a sparse tree of output leaves, independent of the storage
  // metadata shared by tuple projections. Slot 0 has no present or future writes.
  size_t NewValue() {
    values_.emplace_back();
    return values_.size() - 1;
  }

  size_t WrittenValue(size_t producer) {
    auto value = NewValue();
    values_[value].producer = producer;
    Activate(value, kLeaf);
    return value;
  }

  size_t Element(size_t value, size_t index) {
    if (!value) return 0;
    auto found = values_[value].children.find(index);
    if (found != values_[value].children.end()) return found->second;
    const auto child = NewValue();
    values_[child].parent = value;
    values_[child].index = index;
    values_[value].children.emplace(index, child);
    return child;
  }

  // Register existing writes immediately. Only the first activation of a new
  // child replays an edge; later producers join its existing destination node.
  void Include(size_t dest, size_t source, const Expr* dispatch = nullptr, size_t key = 0) {
    Subscribe(source, {dest, dispatch, key});
    while (!pending_.empty()) {
      const auto [src, member, edge] = pending_.back();
      pending_.pop_back();
      if (member != kLeaf) {
        const auto child = values_[src].children.at(member);
        const auto next = Element(edge.dest, member);
        Subscribe(child, {next, edge.dispatch, edge.dispatch ? ChildKey(edge.key, member) : 0});
        continue;
      }
      const auto producer = values_[src].producer;
      const auto write = edge.dispatch ? Forward(edge.dispatch, edge.key, producer) : producer;
      auto& out = values_[edge.dest].producer;
      if (out) {
        AddSource(out, write);
      } else {
        out = Seed(write);
        Activate(edge.dest, kLeaf);
      }
    }
  }

  size_t Invocation(const Expr* dispatch, size_t ret, size_t source) {
    if (!source) return 0;
    auto copy = NewValue();
    Include(copy, source, dispatch, ChildKey(0, ret));
    return copy;
  }

  void Assemble(size_t producer, const std::vector<ExprPtr>& shape, TensorLayout declared,
                std::vector<ExprPtr> strides, TensorLayout layout, bool consistent,
                std::optional<size_t> constraint, std::optional<size_t> source_constraint) {
    if (!producer) return;
    const auto rank = shape.size();
    if (strides.size() < rank) consistent = false;
    if (strides.size() > rank) {
      strides.erase(strides.begin(), strides.end() - static_cast<std::ptrdiff_t>(rank));
    }
    const bool layout_compatible = layout == declared || layout == TensorLayout::DN;
    const bool packed =
        consistent && layout_compatible &&
        ExtentVectorsEqual(strides, tensor_view_semantics::BuildLogicalStridesFromLayout(shape, layout));
    demands_.push_back(
        {producer, {std::move(strides), layout, packed, consistent}, constraint, source_constraint});
  }

  void Propagate(const std::vector<bool>& conflicts, const std::vector<bool>& shape_changes) {
    std::vector<size_t> pending;
    for (auto& demand : demands_) {
      if (demand.constraint && conflicts[*demand.constraint]) {
        demand.layout.consistent = false;
        demand.layout.packed = false;
      }
      if (demand.source_constraint && shape_changes[*demand.source_constraint]) {
        demand.layout.packed = false;
      }
      const auto producer = values_[demand.value].producer;
      if (producer && Merge(nodes_[producer].required, demand.layout)) pending.push_back(producer);
    }
    while (!pending.empty()) {
      const auto id = pending.back();
      pending.pop_back();
      const auto& required = nodes_[id].required;
      if (!required) continue;
      for (auto source : nodes_[id].sources) {
        if (Merge(nodes_[source].required, *required)) pending.push_back(source);
      }
    }
    // Each invocation of a cached helper represents a distinct use of its result.
    // An invocation without an assemble must preserve the standalone write
    // even if another invocation redirected the same helper's output.
    for (const auto id : forwarded_) {
      if (!nodes_[id].required) pending.push_back(id);
    }
    while (!pending.empty()) {
      const auto id = pending.back();
      pending.pop_back();
      if (nodes_[id].standalone) continue;
      nodes_[id].standalone = true;
      for (const auto source : nodes_[id].sources) pending.push_back(source);
    }
  }

  bool Standalone(size_t producer) const { return nodes_[producer].standalone; }

  const std::optional<OutputLayout>& Required(size_t producer) const { return nodes_[producer].required; }

 private:
  static bool Merge(std::optional<OutputLayout>& dst, const OutputLayout& next) {
    if (!dst) {
      dst = next;
      return true;
    }
    const bool consistent = dst->consistent && next.consistent && dst->layout == next.layout &&
                            ExtentVectorsEqual(dst->strides, next.strides);
    const bool packed = dst->packed && next.packed && dst->layout == next.layout;
    const bool changed = consistent != dst->consistent || packed != dst->packed;
    dst->consistent = consistent;
    dst->packed = packed;
    return changed;
  }

  struct Node {
    std::vector<size_t> sources;
    std::optional<OutputLayout> required;
    bool standalone = false;
  };
  struct Demand {
    size_t value;
    OutputLayout layout;
    std::optional<size_t> constraint;
    std::optional<size_t> source_constraint;
  };
  struct Link {
    size_t dest;
    const Expr* dispatch;  // null for a plain tuple/branch/loop join
    size_t key;
  };
  struct Value {
    size_t producer = 0;
    size_t parent = 0;
    size_t index = 0;
    std::unordered_map<size_t, size_t> children;
    std::vector<size_t> active;
    std::vector<Link> users;
  };
  static constexpr size_t kLeaf = std::numeric_limits<size_t>::max();

  void Subscribe(size_t src, Link edge) {
    if (!src || src == edge.dest) return;
    values_[src].users.push_back(edge);
    for (auto member : values_[src].active) pending_.emplace_back(src, member, edge);
  }

  void Activate(size_t id, size_t member) {
    while (id) {
      auto& value = values_[id];
      value.active.push_back(member);
      for (const auto& edge : value.users) pending_.emplace_back(id, member, edge);
      if (value.active.size() != 1) break;
      member = value.index;
      id = value.parent;
    }
  }

  size_t ChildKey(size_t parent, size_t element) {
    auto [entry, inserted] = paths_[parent].try_emplace(element, next_key_);
    if (inserted) ++next_key_;
    return entry->second;
  }

  // Edges and pending activations own indices, never references into a tuple
  // cache or this arena. This matters when a projected loop carry grows later.
  std::vector<Value> values_{1};
  std::vector<std::tuple<size_t, size_t, Link>> pending_;
  std::unordered_map<size_t, std::unordered_map<size_t, size_t>> paths_;
  size_t next_key_ = 1;
  std::vector<Node> nodes_{1};  // 0 has no producer.
  std::unordered_map<const Expr*, std::unordered_map<size_t, size_t>> calls_;
  std::vector<Demand> demands_;
  std::vector<size_t> forwarded_;
};

class AssembleParentStridesOptimizer {
 public:
  ProgramPtr Run(const ProgramPtr& program, const std::unordered_set<std::string>& stride_targets);
};

// ============================================================================
// Pattern 3: AssembleLoopRewriter
//
// InCore-local optimization: when an InCore function body has a ForStmt
// that does tile.assemble accumulation yielding back to iter-arg, and the
// ForStmt result feeds the final tile.store -> return, rewrite the loop
// to use tile.store instead of tile.assemble, with the iter-arg initialized
// from the Out param.
// ============================================================================

/// True when a `tile.assemble` / `tile.store` carries a FIXPIPE epilogue.
///
/// This rewrite turns an in-loop assemble into a store, which changes both the
/// destination *class* (an on-chip tile becomes a GM tensor, and the legal
/// scale-bearing dtype pairs are keyed on exactly that -- see
/// `BackendHandler::FixpipeDest`) and the destination *dtype* (the accumulator
/// tile's, versus the output tensor's, which is what
/// `codegen::EncodeFixpipePreQuant` reads for the signedness field). Carrying
/// the kwargs across unchanged would therefore re-target an epilogue validated
/// for one writeback onto a different one, and re-deriving legality here would
/// duplicate the backend tables inside an optimization.
///
/// So the pattern is declined instead. This costs a loop-fusion opportunity and
/// nothing else; dropping the kwargs silently costs a ReLU or a dequantization
/// scale, and `FixpipeEpilogueValid` cannot catch that afterwards because by
/// then there is no epilogue left to reject.
[[nodiscard]] inline bool HasFixpipeEpilogue(const CallPtr& call) {
  if (!call) return false;
  return GetFixpipeScaleOperand(call) || GetOptionalDoubleKwarg(call->kwargs_, "pre_quant").has_value() ||
         call->GetKwarg<bool>("pre_relu", false);
}

class AssembleLoopRewriter {
 public:
  ProgramPtr Run(const ProgramPtr& program, const std::unordered_set<std::string>& incore_names) {
    std::vector<FunctionPtr> new_functions;
    bool changed = false;

    for (const auto& [gvar, func] : program->functions_) {
      if (!incore_names.count(func->name_)) {
        new_functions.push_back(func);
        continue;
      }
      bool has_out = false;
      for (const auto& dir : func->param_directions_) {
        if (dir == ParamDirection::Out) {
          has_out = true;
          break;
        }
      }
      if (!has_out) {
        new_functions.push_back(func);
        continue;
      }
      auto rewritten = RewriteFunction(func);
      if (rewritten.get() != func.get()) changed = true;
      new_functions.push_back(rewritten);
    }

    if (!changed) return program;
    return std::make_shared<Program>(new_functions, program->name_, program->span_);
  }

 private:
  /// Check if a statement subtree uses a given Var (by raw pointer).
  /// Uses VarDefUseCollector which handles all statement/expression types.
  static bool StmtUsesVar(const StmtPtr& stmt, const Var* var) {
    if (!stmt || !var) return false;
    var_collectors::VarDefUseCollector collector;
    collector.VisitStmt(stmt);
    return collector.var_uses.count(var) > 0;
  }

  // -- Pre-scan: IRVisitor that collects var definitions and return statement --

  class BodyScanner : public IRVisitor {
   public:
    const std::unordered_map<const Var*, AssignStmtPtr>& var_def() const { return var_def_; }
    const ReturnStmtPtr& return_stmt() const { return return_stmt_; }

   protected:
    void VisitStmt_(const AssignStmtPtr& op) override { var_def_[op->var_.get()] = op; }
    void VisitStmt_(const ReturnStmtPtr& op) override { return_stmt_ = op; }

   private:
    std::unordered_map<const Var*, AssignStmtPtr> var_def_;
    ReturnStmtPtr return_stmt_;
  };

  // -- Mutation: IRMutator that rewrites matching ForStmt patterns -----------

  class LoopRewriteMutator : public IRMutator {
   public:
    struct StoreReturnInfo {
      const Var* store_var;
      const Var* out_param;
      size_t return_index;
    };

    LoopRewriteMutator(const std::unordered_map<const Var*, size_t>& out_var_to_param_idx,
                       const std::unordered_map<const Var*, const StoreReturnInfo*>& for_return_to_store,
                       const std::unordered_set<const Var*>& dead_create_vars,
                       const std::unordered_set<const Var*>& dead_store_vars,
                       const std::unordered_map<const Var*, VarPtr>& return_var_remap,
                       const FunctionPtr& func)
        : out_var_to_param_idx_(out_var_to_param_idx),
          for_return_to_store_(for_return_to_store),
          dead_create_vars_(dead_create_vars),
          dead_store_vars_(dead_store_vars),
          return_var_remap_(return_var_remap),
          func_(func) {}

   protected:
    StmtPtr VisitStmt_(const ForStmtPtr& op) override {
      if (op->iter_args_.size() != 1 || op->return_vars_.size() != 1) {
        return IRMutator::VisitStmt_(op);
      }

      auto fret_it = for_return_to_store_.find(op->return_vars_[0].get());
      if (fret_it == for_return_to_store_.end()) {
        return IRMutator::VisitStmt_(op);
      }
      const auto& store_info = *fret_it->second;

      auto loop_body_stmts = FlattenToStmts(op->body_);
      auto yield = transform_utils::FindYieldStmt(op->body_);
      if (!yield || yield->value_.size() != 1) {
        return IRMutator::VisitStmt_(op);
      }

      const IterArg* iter_arg = op->iter_args_[0].get();

      // Find the tile.assemble call
      AssignStmtPtr assemble_assign;
      for (const auto& body_stmt : loop_body_stmts) {
        auto assign = As<AssignStmt>(body_stmt);
        if (!assign) continue;
        auto call = As<Call>(assign->value_);
        if (!call || !IsOp(call, "tile.assemble")) continue;
        // Declined rather than rewritten -- see HasFixpipeEpilogue.
        if (HasFixpipeEpilogue(call)) continue;
        if (call->args_.size() < 3) continue;
        const Var* arg0_raw = nullptr;
        if (auto v = As<Var>(call->args_[0])) arg0_raw = v.get();
        if (auto ia = As<IterArg>(call->args_[0])) arg0_raw = ia.get();
        if (arg0_raw != iter_arg) continue;
        assemble_assign = assign;
        break;
      }

      if (!assemble_assign) return IRMutator::VisitStmt_(op);

      // --- Rewrite: tile.assemble -> tile.store ---

      auto out_param_var = func_->params_[out_var_to_param_idx_.at(store_info.out_param)];
      auto out_tensor_type = As<TensorType>(out_param_var->GetType());
      INTERNAL_CHECK_SPAN(out_tensor_type, out_param_var->span_)
          << "Internal error: Out param should be TensorType";

      auto new_iter_arg = std::make_shared<IterArg>(op->iter_args_[0]->name_hint_, out_tensor_type,
                                                    out_param_var, op->iter_args_[0]->span_);

      auto assemble_call = As<Call>(assemble_assign->value_);
      auto& op_registry = OpRegistry::GetInstance();
      auto store_call =
          op_registry.Create("tile.store", {assemble_call->args_[1], assemble_call->args_[2], new_iter_arg},
                             assemble_assign->value_->span_);
      auto store_result_var = std::make_shared<Var>(assemble_assign->var_->name_hint_, store_call->GetType(),
                                                    assemble_assign->span_);

      std::vector<StmtPtr> new_loop_stmts;
      for (const auto& body_stmt : loop_body_stmts) {
        if (body_stmt.get() == assemble_assign.get()) {
          auto store_assign = MutableCopy(assemble_assign);
          store_assign->var_ = store_result_var;
          store_assign->value_ = store_call;
          new_loop_stmts.push_back(std::move(store_assign));
        } else if (auto y = As<YieldStmt>(body_stmt)) {
          auto new_yield = MutableCopy(y);
          new_yield->value_ = std::vector<ExprPtr>{store_result_var};
          new_loop_stmts.push_back(std::move(new_yield));
        } else {
          new_loop_stmts.push_back(body_stmt);
        }
      }

      auto new_loop_body = SeqStmts::Flatten(std::move(new_loop_stmts), op->body_->span_);
      auto new_return_var = return_var_remap_.at(store_info.store_var);

      auto result = MutableCopy(op);
      result->iter_args_ = std::vector<IterArgPtr>{new_iter_arg};
      result->body_ = new_loop_body;
      result->return_vars_ = std::vector<VarPtr>{new_return_var};
      return result;
    }

    StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
      if (dead_create_vars_.count(op->var_.get()) || dead_store_vars_.count(op->var_.get())) {
        return std::make_shared<SeqStmts>(std::vector<StmtPtr>{}, op->span_);
      }
      return IRMutator::VisitStmt_(op);
    }

    StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
      auto visited = IRMutator::VisitStmt_(op);
      auto seq = As<SeqStmts>(visited);
      if (!seq) return visited;
      // Filter out empty SeqStmts children (from deleted statements)
      std::vector<StmtPtr> filtered;
      for (const auto& s : seq->stmts_) {
        if (auto child_seq = As<SeqStmts>(s)) {
          if (child_seq->stmts_.empty()) continue;
        }
        filtered.push_back(s);
      }
      if (filtered.size() == seq->stmts_.size()) return seq;
      return SeqStmts::Flatten(std::move(filtered), seq->span_);
    }

    StmtPtr VisitStmt_(const ReturnStmtPtr& op) override {
      if (return_var_remap_.empty()) return op;
      std::vector<ExprPtr> new_ret_values;
      bool remapped = false;
      for (const auto& v : op->value_) {
        auto var = As<Var>(v);
        if (var) {
          auto remap_it = return_var_remap_.find(var.get());
          if (remap_it != return_var_remap_.end()) {
            new_ret_values.push_back(remap_it->second);
            remapped = true;
            continue;
          }
        }
        new_ret_values.push_back(v);
      }
      if (!remapped) return op;
      auto result = MutableCopy(op);
      result->value_ = std::move(new_ret_values);
      return result;
    }

   private:
    const std::unordered_map<const Var*, size_t>& out_var_to_param_idx_;
    const std::unordered_map<const Var*, const StoreReturnInfo*>& for_return_to_store_;
    const std::unordered_set<const Var*>& dead_create_vars_;
    const std::unordered_set<const Var*>& dead_store_vars_;
    const std::unordered_map<const Var*, VarPtr>& return_var_remap_;
    const FunctionPtr& func_;
  };

  /// Rewrite assemble-loop pattern in an InCore function.
  FunctionPtr RewriteFunction(const FunctionPtr& func) {
    // Pre-scan: collect var definitions and return statement
    BodyScanner scanner;
    scanner.VisitStmt(func->body_);
    const auto& var_def = scanner.var_def();
    const auto& return_stmt = scanner.return_stmt();
    if (!return_stmt) return func;

    // Identify Out params
    std::unordered_map<const Var*, size_t> out_var_to_param_idx;
    for (size_t i = 0; i < func->params_.size(); ++i) {
      if (i < func->param_directions_.size() && func->param_directions_[i] == ParamDirection::Out) {
        out_var_to_param_idx[func->params_[i].get()] = i;
      }
    }
    if (out_var_to_param_idx.empty()) return func;

    // Map return values -> tile.store -> Out params
    using StoreReturnInfo = LoopRewriteMutator::StoreReturnInfo;
    std::vector<StoreReturnInfo> store_returns;

    for (size_t ret_i = 0; ret_i < return_stmt->value_.size(); ++ret_i) {
      auto ret_var = As<Var>(return_stmt->value_[ret_i]);
      if (!ret_var) continue;
      auto def_it = var_def.find(ret_var.get());
      if (def_it == var_def.end()) continue;
      auto call = As<Call>(def_it->second->value_);
      if (!call || !IsOp(call, "tile.store")) continue;
      // The rewrite deletes this store; an epilogue on it would go with it.
      if (HasFixpipeEpilogue(call)) continue;
      if (call->args_.size() < 3) continue;
      auto out_tensor = As<Var>(call->args_[2]);
      if (!out_tensor || !out_var_to_param_idx.count(out_tensor.get())) continue;
      store_returns.push_back({ret_var.get(), out_tensor.get(), ret_i});
    }
    if (store_returns.empty()) return func;

    // Map ForStmt return_var -> which store_return it feeds
    std::unordered_map<const Var*, const StoreReturnInfo*> for_return_to_store;
    for (const auto& sr : store_returns) {
      auto def_it = var_def.find(sr.store_var);
      if (def_it == var_def.end()) continue;
      auto call = As<Call>(def_it->second->value_);
      if (!call || !IsOp(call, "tile.store")) continue;
      auto tile_data_var = As<Var>(call->args_[0]);
      if (!tile_data_var) continue;
      for_return_to_store[tile_data_var.get()] = &sr;
    }

    // Pre-compute dead sets by scanning ForStmts for pattern matches.
    // This must happen before the IRMutator pass because dead tile.create
    // statements may appear before the ForStmt they correspond to.
    std::unordered_set<const Var*> dead_create_vars;
    std::unordered_set<const Var*> dead_store_vars;
    std::unordered_map<const Var*, VarPtr> return_var_remap;

    class ForStmtMatchScanner : public IRVisitor {
     public:
      ForStmtMatchScanner(const std::unordered_map<const Var*, const StoreReturnInfo*>& for_return_to_store,
                          const std::unordered_map<const Var*, size_t>& out_var_to_param_idx,
                          const FunctionPtr& func, std::unordered_set<const Var*>& dead_create_vars,
                          std::unordered_set<const Var*>& dead_store_vars,
                          std::unordered_map<const Var*, VarPtr>& return_var_remap)
          : for_return_to_store_(for_return_to_store),
            out_var_to_param_idx_(out_var_to_param_idx),
            func_(func),
            dead_create_vars_(dead_create_vars),
            dead_store_vars_(dead_store_vars),
            return_var_remap_(return_var_remap) {}

      [[nodiscard]] bool matched() const { return matched_; }

     protected:
      void VisitStmt_(const ForStmtPtr& op) override {
        IRVisitor::VisitStmt_(op);
        if (op->iter_args_.size() != 1 || op->return_vars_.size() != 1) return;

        auto fret_it = for_return_to_store_.find(op->return_vars_[0].get());
        if (fret_it == for_return_to_store_.end()) return;
        const auto& store_info = *fret_it->second;

        auto loop_body_stmts = FlattenToStmts(op->body_);
        auto yield = transform_utils::FindYieldStmt(op->body_);
        if (!yield || yield->value_.size() != 1) return;

        const IterArg* iter_arg = op->iter_args_[0].get();

        AssignStmtPtr assemble_assign;
        for (const auto& body_stmt : loop_body_stmts) {
          auto assign = As<AssignStmt>(body_stmt);
          if (!assign) continue;
          auto call = As<Call>(assign->value_);
          if (!call || !IsOp(call, "tile.assemble")) continue;
          // Must decline on exactly the same condition as the mutator above, or
          // the store below would be marked dead for a loop that is never rewritten.
          if (HasFixpipeEpilogue(call)) continue;
          if (call->args_.size() < 3) continue;
          const Var* arg0_raw = nullptr;
          if (auto v = As<Var>(call->args_[0])) arg0_raw = v.get();
          if (auto ia = As<IterArg>(call->args_[0])) arg0_raw = ia.get();
          if (arg0_raw != iter_arg) continue;
          assemble_assign = assign;
          break;
        }
        if (!assemble_assign) return;

        auto yield_var = As<Var>(yield->value_[0]);
        if (!yield_var || yield_var.get() != assemble_assign->var_.get()) return;

        bool iter_arg_used_elsewhere = false;
        for (const auto& body_stmt : loop_body_stmts) {
          if (body_stmt.get() == assemble_assign.get()) continue;
          if (As<YieldStmt>(body_stmt)) continue;
          if (StmtUsesVar(body_stmt, iter_arg)) {
            iter_arg_used_elsewhere = true;
            break;
          }
        }
        if (iter_arg_used_elsewhere) return;

        // Pattern matched — record dead sets
        matched_ = true;
        auto init_var = As<Var>(op->iter_args_[0]->initValue_);
        if (init_var) dead_create_vars_.insert(init_var.get());
        dead_store_vars_.insert(store_info.store_var);

        auto out_param_var = func_->params_[out_var_to_param_idx_.at(store_info.out_param)];
        auto out_tensor_type = As<TensorType>(out_param_var->GetType());
        INTERNAL_CHECK_SPAN(out_tensor_type, out_param_var->span_)
            << "Internal error: Out param should be TensorType";
        auto new_return_var = std::make_shared<Var>(op->return_vars_[0]->name_hint_, out_tensor_type,
                                                    op->return_vars_[0]->span_);
        return_var_remap_[store_info.store_var] = new_return_var;
      }

     private:
      const std::unordered_map<const Var*, const StoreReturnInfo*>& for_return_to_store_;
      const std::unordered_map<const Var*, size_t>& out_var_to_param_idx_;
      const FunctionPtr& func_;
      std::unordered_set<const Var*>& dead_create_vars_;
      std::unordered_set<const Var*>& dead_store_vars_;
      std::unordered_map<const Var*, VarPtr>& return_var_remap_;
      bool matched_ = false;
    };

    ForStmtMatchScanner match_scanner(for_return_to_store, out_var_to_param_idx, func, dead_create_vars,
                                      dead_store_vars, return_var_remap);
    match_scanner.VisitStmt(func->body_);
    if (!match_scanner.matched()) return func;

    // Apply the IRMutator using pre-computed dead sets
    LoopRewriteMutator mutator(out_var_to_param_idx, for_return_to_store, dead_create_vars, dead_store_vars,
                               return_var_remap, func);
    auto new_body = mutator.VisitStmt(func->body_);

    return std::make_shared<Function>(func->name_, func->params_, func->param_directions_,
                                      func->return_types_, new_body, func->span_, func->func_type_,
                                      func->level_, func->role_, func->attrs_,
                                      func->requires_runtime_binding_, func->ir_stage_);
  }
};

// ============================================================================
// Pattern 4: SliceInputStridesOptimizer
//
// Resolve GM storage across every orchestration path before specializing a kernel.
// A generated kernel has one addressing contract for each formal parameter.
// ============================================================================

class SliceInputStridesOptimizer {
 public:
  ProgramPtr Run(const ProgramPtr& program, const std::unordered_set<std::string>& incore_names,
                 OutputDestinations* outputs = nullptr) {
    auto input_shapes = Analyze(program, incore_names, outputs);
    if (input_shapes.empty()) return program;

    std::vector<FunctionPtr> new_functions;
    for (const auto& [gvar, func] : program->functions_) {
      new_functions.push_back(func);
    }

    Apply(new_functions, incore_names, input_shapes);

    return std::make_shared<Program>(new_functions, program->name_, program->span_);
  }

 private:
  // func_name -> { param_index -> resolved physical strides and layout }.
  struct InputMetadata {
    std::vector<ExprPtr> dimensions;
    TensorLayout layout = TensorLayout::ND;
  };
  using InputShapeMap = std::unordered_map<std::string, std::unordered_map<size_t, InputMetadata>>;

  static TypePtr WithView(const TensorTypePtr& tensor, const std::vector<ExprPtr>& shape, TensorView view) {
    if (auto distributed = As<DistributedTensorType>(tensor)) {
      return std::make_shared<DistributedTensorType>(shape, tensor->dtype_, tensor->memref_, std::move(view),
                                                     distributed->window_buffer_);
    }
    return std::make_shared<TensorType>(shape, tensor->dtype_, tensor->memref_, std::move(view));
  }

  static bool IsTensorMetadataView(const CallPtr& call) {
    return IsOp(call, "tensor.transpose") || IsOp(call, "tensor.view") || IsOp(call, "tensor.reshape") ||
           IsOp(call, "tensor.reinterpret_view") || IsOp(call, "tensor.set_validshape");
  }

  class SliceAnalyzer : public IRVisitor {
   public:
    SliceAnalyzer(const ProgramPtr& program, const std::unordered_set<std::string>& incore_names,
                  OutputDestinations* outputs = nullptr)
        : program_(program), incore_names_(incore_names), outputs_(outputs) {
      for (const auto& [gvar, func] : program->functions_) functions_.emplace(func->name_, func);
    }

    void AnalyzeFunctions() {
      // Index each body once. Analyze a helper on its first call so returned
      // views are available immediately; later callers constrain its bindings
      // without rescanning the body, just like loop backedges.
      class CalleeCollector : public IRVisitor {
       public:
        std::vector<std::string> names;
        void VisitExpr_(const CallPtr& call) override {
          if (As<GlobalVar>(call->op_)) names.push_back(call->op_->name_);
          IRVisitor::VisitExpr_(call);
        }
        void VisitExpr_(const SubmitPtr& call) override {
          if (As<GlobalVar>(call->op_)) names.push_back(call->op_->name_);
          IRVisitor::VisitExpr_(call);
        }
      };
      std::unordered_map<std::string, size_t> incoming;
      std::unordered_map<std::string, std::vector<std::string>> outgoing;
      for (const auto& [name, func] : functions_) {
        if (!incore_names_.count(name)) incoming.emplace(name, 0);
      }
      for (const auto& [name, count] : incoming) {
        CalleeCollector collector;
        collector.VisitStmt(functions_.at(name)->body_);
        for (const auto& callee : collector.names) {
          if (auto edge = incoming.find(callee); edge != incoming.end()) {
            ++edge->second;
            outgoing[name].push_back(callee);
          }
        }
      }
      std::vector<std::string> ready;
      for (const auto& [name, count] : incoming) {
        if (count == 0) ready.push_back(name);
      }
      size_t visited = 0;
      while (!ready.empty()) {
        auto name = std::move(ready.back());
        ready.pop_back();
        AnalyzeFunction(functions_.at(name));
        helper_order_.push_back(functions_.at(name).get());
        ++visited;
        for (const auto& callee : outgoing[name]) {
          if (--incoming.at(callee) == 0) ready.push_back(callee);
        }
      }
      CHECK_SPAN(visited == incoming.size(), program_->span_)
          << "Tensor stride propagation requires an acyclic orchestration call graph";
    }

    void AnalyzeFunction(const FunctionPtr& func) {
      if (analyzed_.count(func->name_)) return;
      CHECK_SPAN(analyzing_.insert(func->name_).second, func->span_)
          << "Tensor stride propagation requires an acyclic orchestration call graph";
      // Parameters exist before any branch, even without caller-derived storage.
      // Seed them so non-SSA parameter writes remain visible at branch joins.
      const auto& bindings = caller_bindings_[func->name_];
      for (bool bind_scalars : {true, false}) {
        for (size_t i = 0; i < func->params_.size(); ++i) {
          const auto* param = func->params_[i].get();
          if (IsA<ScalarType>(param->GetType()) != bind_scalars) continue;
          const auto bound = bindings.find(i);
          auto value = bound == bindings.end() ? StorageAtDefinition(param->GetType()) : bound->second;
          if (bound != bindings.end()) {
            value.parameter = param;
            formal_slots_[param] = i;
          }
          BindStorage(param, std::move(value));
        }
      }
      auto previous = current_function_;
      current_function_ = func->name_;
      VisitStmt(func->body_);
      current_function_ = std::move(previous);
      analyzing_.erase(func->name_);
      analyzed_.insert(func->name_);
    }

    InputShapeMap result() {
      // A later caller or backedge can introduce a slice or disprove packed ND
      // storage. Each fact propagates once per edge, including around cycles.
      std::vector<std::vector<size_t>> dependents(constraints_.size());
      std::vector<bool> pitch_conflict(constraints_.size());
      std::vector<size_t> pending;
      for (size_t i = 0; i < constraints_.size(); ++i) {
        for (const auto parent : constraints_[i].parents) dependents[parent].push_back(i);
        pitch_conflict[i] = !constraints_[i].consistent;
        if (constraints_[i].sliced || !constraints_[i].packed_nd || pitch_conflict[i] ||
            constraints_[i].shape_changes) {
          pending.push_back(i);
        }
      }
      while (!pending.empty()) {
        auto index = pending.back();
        pending.pop_back();
        for (const auto dependent : dependents[index]) {
          auto& child = constraints_[dependent];
          const bool sliced = child.sliced || constraints_[index].sliced;
          const bool conflict = pitch_conflict[dependent] || pitch_conflict[index];
          const bool packed_nd = child.packed_nd && constraints_[index].packed_nd &&
                                 !(child.uses_inherited_pitch && pitch_conflict[index]);
          const bool shape_changes = child.shape_changes || constraints_[index].shape_changes;
          if (sliced == child.sliced && packed_nd == child.packed_nd &&
              conflict == pitch_conflict[dependent] && shape_changes == child.shape_changes) {
            continue;
          }
          child.sliced = sliced;
          child.shape_changes = shape_changes;
          child.packed_nd = packed_nd;
          pitch_conflict[dependent] = conflict;
          pending.push_back(dependent);
        }
      }
      // Parent questions are in calling helpers, hence precede this function
      // in the existing topological order. No re-expansion of call paths.
      for (const auto* helper : helper_order_) {
        auto found = axis_proofs_.find(helper);
        if (found == axis_proofs_.end()) continue;
        for (auto& [key, proof] : found->second) {
          proof.holds &= proof.observed;
          for (const bool* condition : proof.prerequisites) proof.holds &= *condition;
          for (auto index : proof.stable_shapes) proof.holds &= !constraints_[index].shape_changes;
        }
      }
      if (outputs_) RecordOutputSites(pitch_conflict);
      auto consensus = CollectStaticConsensus(pitch_conflict);
      for (const auto& root : external_roots_) {
        const auto& binding = external_bindings_.at(root.function->name_).at(root.param);
        const bool runtime_strides =
            UsesRuntimeDescriptor(*root.function, root.param) ||
            UsesPackedRuntimeStrides(*root.function, root.param, binding, pitch_conflict);
        auto& roots = runtime_strides ? descriptor_roots_ : constraint_roots_;
        roots.push_back(root.constraint);
      }
      // Loop backedges are known only after visiting their bodies. Validate the
      // constraints reachable from kernel operands once, including operands used
      // inside the loop. Indexed edges permit cycles without a fixed-point walk.
      // Extern operands can keep different pitches after a join, but a
      // zero-copy reshape still needs packed input on every incoming path.
      ValidateConstraints(descriptor_roots_, false);
      ValidateConstraints(std::move(constraint_roots_), true);

      ApplyStaticConsensus(consensus);
      for (const auto& [name, params] : external_bindings_) {
        for (const auto& [index, binding] : params) {
          if (!binding.sliced && (!binding.constraint || !constraints_[*binding.constraint].sliced)) continue;
          const auto& function = *functions_.at(name);
          if (UsesPackedRuntimeStrides(function, index, binding, pitch_conflict)) continue;
          if (UsesRuntimeDescriptor(function, index)) {
            if (binding.consistent && !binding.strides.empty() &&
                (!binding.constraint || !pitch_conflict[*binding.constraint]) &&
                std::all_of(binding.strides.begin(), binding.strides.end(),
                            [](const ExprPtr& stride) { return As<ConstInt>(stride) != nullptr; })) {
              result_[name][index] = {binding.strides, binding.layout};
            }
            continue;
          }
          CHECK_SPAN(binding.consistent && !binding.strides.empty(), *binding.span)
              << "External kernel sliced tensor argument requires one consistent static stride per parameter "
                 "across all call sites; pass the full parent tensor and use parent-relative indices instead";
          for (const auto& stride : binding.strides) {
            CHECK_SPAN(As<ConstInt>(stride), *binding.span)
                << "External kernel sliced tensor argument requires static physical strides; pass the full "
                   "parent tensor and use parent-relative indices instead";
          }
          result_[name][index] = {binding.strides, binding.layout};
        }
      }
      return result_;
    }

   protected:
    void VisitStmt_(const AssignStmtPtr& op) override {
      // Snapshot operand metadata at each definition, including before SSA
      // conversion, when an assignment may reuse a variable identity.
      auto value = ResolveStorage(op->value_);
      IRVisitor::VisitStmt_(op);
      BindStorage(op->var_.get(), std::move(value));
    }

    void VisitExpr_(const CallPtr& op) override {
      if (outputs_ && IsOp(op, "tensor.assemble")) {
        const auto parent = ResolveStorage(op->args_[0]);
        const auto source = ResolveStorage(op->args_[1]);
        if (auto type = AsTensorTypeLike(op->args_[1]->GetType()); source.writes && type) {
          auto shape = source.shape.empty() ? NormalizeExtents(type->shape_) : source.shape;
          const auto declared = type->tensor_view_ ? type->tensor_view_->layout : TensorLayout::ND;
          outputs_->Assemble(source.writes, shape, declared, parent.strides, parent.layout,
                             parent.consistent && shape.size() == type->shape_.size(), parent.constraint,
                             source.constraint);
        }
      }
      AnalyzeCall(op->op_, op->args_, op->span_, false);
      IRVisitor::VisitExpr_(op);
      // A pre-SSA Out/InOut scalar call may overwrite a known local extent.
      // A Submit copies scalar arguments.
      if (!As<GlobalVar>(op->op_)) return;
      auto callee = functions_.find(op->op_->name_);
      if (callee == functions_.end()) return;
      const auto& directions = callee->second->param_directions_;
      for (size_t i = 0; i < op->args_.size() && i < directions.size(); ++i) {
        if (directions[i] != ParamDirection::In && As<ScalarType>(op->args_[i]->GetType())) {
          if (auto var = AsVarLike(op->args_[i])) BindStorage(var.get(), {});
        }
      }
    }

    void VisitExpr_(const SubmitPtr& op) override {
      AnalyzeCall(op->op_, op->args_, op->span_, true);
      IRVisitor::VisitExpr_(op);
    }

    void VisitStmt_(const EvalStmtPtr& op) override {
      if (outputs_) ResolveStorage(op->expr_);
      IRVisitor::VisitStmt_(op);
    }

    void VisitStmt_(const ReturnStmtPtr& op) override {
      ValueGroups values;
      for (const auto& value : op->value_) values.push_back(ResolveStorage(value));
      const auto& signature = functions_.at(current_function_)->return_types_;
      if (values.size() == 1 && signature.size() > 1 && TupleSize(values.front()) == signature.size()) {
        // A forwarded tuple may spell several flat return positions. A single
        // declared TupleType remains one nested value, as required by Submit.
        auto tuple = values.front();
        values.clear();
        for (size_t i = 0; i < signature.size(); ++i) values.push_back(TupleElement(tuple, i));
      }
      auto [found, inserted] = returned_storage_.emplace(current_function_, values);
      if (!inserted) {
        for (size_t i = 0; i < values.size() && i < found->second.size(); ++i) {
          found->second[i] = MergeStorage(found->second[i], values[i], op->span_);
        }
      }
      IRVisitor::VisitStmt_(op);
    }

    void VisitStmt_(const ForStmtPtr& op) override {
      auto initial = SeedLoop(op->iter_args_, op->span_);
      IRVisitor::VisitStmt_(op);
      FinishLoop(initial, op->body_, op->return_vars_);
    }

    void VisitStmt_(const WhileStmtPtr& op) override {
      auto initial = SeedLoop(op->iter_args_, op->span_);
      IRVisitor::VisitStmt_(op);
      FinishLoop(initial, op->body_, op->return_vars_);
    }

    void VisitStmt_(const IfStmtPtr& op) override {
      VisitExpr(op->condition_);
      auto then_result = AnalyzeBranch(op->then_body_);
      auto else_result = op->else_body_ ? AnalyzeBranch(*op->else_body_) : BranchResult{};
      // Both arms start from the incoming bindings. Join only written keys;
      // unrelated storage entries are neither copied nor scanned.
      for (const auto& [key, value] : then_result.bindings) {
        auto other = else_result.bindings.find(key);
        BindStorage(key, MergeStorage(
                             value, other == else_result.bindings.end() ? CurrentStorage(key) : other->second,
                             op->span_));
      }
      for (const auto& [key, value] : else_result.bindings) {
        if (!then_result.bindings.count(key)) {
          BindStorage(key, MergeStorage(CurrentStorage(key), value, op->span_));
        }
      }
      for (size_t i = 0; i < op->return_vars_.size(); ++i) {
        auto value = i < then_result.yielded.size() ? then_result.yielded[i] : Storage{};
        const auto other = i < else_result.yielded.size() ? else_result.yielded[i] : Storage{};
        BindStorage(op->return_vars_[i].get(), MergeStorage(value, other, op->span_));
      }
    }

   private:
    struct LazyTuple;
    struct Storage {
      size_t writes = 0;  // Sparse output value; distinct from a leaf's producer ID.
      ExprPtr scalar_value;
      const Var* parameter = nullptr;  // Unmodified helper formal, never a derived view.
      std::vector<ExprPtr> shape;
      std::vector<ExprPtr> strides;
      TensorLayout layout = TensorLayout::ND;
      bool sliced = false;
      bool packed_nd = false;
      bool consistent = true;
      const Span* span = nullptr;
      std::optional<size_t> constraint;
      std::shared_ptr<const std::vector<Storage>> elements;
      LazyTuple* lazy = nullptr;
    };
    struct LazyTuple {
      Storage initial;
      size_t size;
      const Span* span;
      std::vector<Storage> alternatives;
      std::unordered_map<size_t, Storage> projected;
    };

    struct StrideConstraint {
      bool consistent = true;
      bool sliced = false;
      bool packed_nd = false;
      const Span* span;
      std::vector<size_t> parents;
      bool uses_inherited_pitch = false;
      bool requires_packed_nd = false;
      bool shape_changes = false;
      // Graph slots share a group while every invocation supplies the same descriptor.
      size_t descriptor_group = 0;
    };
    // Record the actual storage and the per-dispatch wrapper proof separately.
    // Two packed tensors may have different pitches when the kernel recovers
    // their different widths at runtime.
    struct OutputSite {
      ExprPtr dispatch;
      FunctionPtr callee;
      size_t index;
      size_t supplied;
      Storage storage;
    };
    // One question per requested (scalar parameter, tensor parameter, axis).
    // No caller's scalar value is ever bound as the helper's scalar constant.
    struct AxisProof {
      bool holds = true;
      bool observed = false;
      // Parent proofs and identity backedges live in node-based maps for this analysis.
      std::vector<const bool*> prerequisites;
      std::vector<size_t> stable_shapes;
    };
    struct ScalarCarry {
      ExprPtr initial;
      bool unchanged = false;
    };
    // Tie each conclusion to the shape premise it actually needs. Later callers
    // invalidate only proofs that depend on a stable shape.
    struct ShapeProof {
      bool holds;
      std::optional<size_t> stable_shape;

      [[nodiscard]] bool Holds(const std::vector<StrideConstraint>& constraints) const {
        return holds && (!stable_shape || !constraints[*stable_shape].shape_changes);
      }
    };
    struct StaticSite {
      const Function* callee;
      size_t index;
      Storage storage;
      std::vector<ExprPtr> expected;
      ShapeProof implicit;
      ShapeProof runtime_packed;
      std::vector<std::pair<std::optional<size_t>, bool>> shared_dimensions;
      std::vector<size_t> explicit_stride_sources;
      std::vector<const AxisProof*> scalar_axes;
      bool dynamic_dn = false;
    };
    struct Consensus {
      const StaticSite* first;
      bool implicit = true;
      bool consistent = true;
    };
    struct DimensionSource {
      size_t parameter;
      std::optional<size_t> constraint;
      bool needs_exact_division = false;
    };
    struct DimensionBindings {
      std::unordered_map<const Var*, ExprPtr> values;
      std::unordered_map<const Var*, DimensionSource> sources;
      std::unordered_map<size_t, std::vector<std::pair<size_t, const AxisProof*>>> scalar_axes;
    };

    struct ExternalRoot {
      const Function* function;
      size_t param;
      size_t constraint;
    };

    static bool AcceptsPackedND(const std::optional<TensorView>& view, const std::vector<ExprPtr>& packed) {
      return !view || (view->layout == TensorLayout::ND &&
                       (view->stride.empty() || ExtentVectorsEqual(view->stride, packed)));
    }

    // An opaque kernel receives a runtime descriptor. Its row pitch can vary
    // when every reaching allocation/view has the packed strides of its own
    // runtime shape. An explicit strided formal still requires specialization.
    bool UsesPackedRuntimeStrides(const Function& function, size_t param, const Storage& value,
                                  const std::vector<bool>& pitch_conflict) const {
      if (!function.HasAttr(kAttrExternalSource) || !value.packed_nd ||
          (value.constraint && !constraints_[*value.constraint].packed_nd)) {
        return false;
      }
      const auto formal = AsTensorTypeLike(function.params_[param]->GetType());
      if (!formal || formal->shape_.size() != value.strides.size()) return false;
      const auto expected =
          tensor_view_semantics::BuildLogicalStridesFromLayout(formal->shape_, TensorLayout::ND);
      if (!AcceptsPackedND(formal->tensor_view_, expected)) return false;
      bool dynamic = false;
      for (size_t i = 0; i < value.strides.size(); ++i) {
        if (As<ConstInt>(expected[i])) {
          if (!ExtentsEqual(expected[i], value.strides[i])) return false;
          // Only the innermost unit stride follows from packed ND alone. A
          // fixed outer stride must remain true for all incoming layouts.
          if (i + 1 < expected.size() && value.constraint && pitch_conflict[*value.constraint]) return false;
        }
        dynamic |= !As<ConstInt>(value.strides[i]);
      }
      return dynamic;
    }
    using ValueGroups = std::vector<Storage>;
    using Bindings = std::unordered_map<const Var*, Storage>;
    using UndoBindings = std::unordered_map<const Var*, std::optional<Storage>>;
    struct BranchResult {
      ValueGroups yielded;
      Bindings bindings;
    };

    static bool UsesRuntimeDescriptor(const Function& func, size_t index) {
      if (!func.HasAttr(kAttrExternalSource)) return false;
      auto tensor = AsTensorTypeLike(func.params_[index]->GetType());
      // With dynamic inner extents, packed runtime pitch also depends on the
      // operand's runtime shape. Those operands need the packed-storage proof.
      return tensor && !tensor->tensor_view_.has_value() && !tensor->shape_.empty() &&
             std::all_of(tensor->shape_.begin() + 1, tensor->shape_.end(),
                         [](const ExprPtr& extent) { return As<ConstInt>(extent) != nullptr; });
    }

    void ValidateConstraints(std::vector<size_t> pending, bool require_consensus) {
      if (pending.empty()) return;
      std::vector<bool> visited(constraints_.size(), false);
      while (!pending.empty()) {
        const auto index = pending.back();
        pending.pop_back();
        if (visited[index]) continue;
        visited[index] = true;
        const auto& constraint = constraints_[index];
        if (!require_consensus && constraint.requires_packed_nd) {
          constraint_roots_.push_back(index);
          continue;
        }
        if (require_consensus) {
          CHECK_SPAN(constraint.consistent, *constraint.span)
              << "Kernel tensor argument requires consistent physical strides across loop carries and "
                 "branches, "
                 "and graph calls; tensor.reshape requires packed ND storage, as does shaped ND tensor.view; "
                 "pass the full parent tensor and use parent-relative indices instead";
        }
        pending.insert(pending.end(), constraint.parents.begin(), constraint.parents.end());
      }
    }

    Storage CurrentStorage(const Var* expr) {
      if (auto found = storage_.find(expr); found != storage_.end()) {
        return found->second;
      }
      return StorageAtDefinition(expr->GetType());
    }

    void BindStorage(const Var* expr, Storage value) {
      if (!branch_undo_.empty() && !branch_undo_.back().count(expr)) {
        auto previous = storage_.find(expr);
        branch_undo_.back().emplace(
            expr, previous == storage_.end() ? std::nullopt : std::optional<Storage>(previous->second));
      }
      if (!value.scalar_value && As<ScalarType>(expr->GetType())) {
        // A pre-SSA Var can be assigned again. Tensor descriptors keep the
        // value of an unknown scalar at this definition, just as they keep constants.
        value.scalar_value = std::make_shared<Var>(expr->name_hint_, expr->GetType(), expr->span_);
      }
      storage_[expr] = std::move(value);
    }

    BranchResult AnalyzeBranch(const StmtPtr& body) {
      branch_undo_.emplace_back();
      VisitStmt(body);
      BranchResult result{YieldValues(body), {}};
      auto undo = std::move(branch_undo_.back());
      branch_undo_.pop_back();
      for (const auto& [key, previous] : undo) {
        if (previous) {
          result.bindings.emplace(key, storage_.at(key));
          storage_[key] = *previous;
        } else {
          // Local definitions escape only through explicit yields. Exporting
          // them here would re-merge each one at every enclosing branch.
          storage_.erase(key);
        }
      }
      return result;
    }

    size_t AddConstraint(Storage& info, const Span& span) {
      StrideConstraint constraint{info.consistent, info.sliced, info.packed_nd, &span, {}};
      if (info.constraint) constraint.parents.push_back(*info.constraint);
      const auto index = constraints_.size();
      info.constraint = index;
      constraints_.push_back(std::move(constraint));
      return index;
    }

    // The proof for a derived view compares the strides inherited from the
    // first incoming binding. Later callers/backedges may supply packed parents
    // with a different pitch. A whole parent remains packed, but a window
    // inferred from that first pitch is no longer known to be packed.
    void RecordInheritedPitch(Storage& info, const Span& span) {
      if (info.packed_nd && info.constraint) {
        constraints_[AddConstraint(info, span)].uses_inherited_pitch = true;
      }
    }

    void Constrain(size_t index, const Storage& initial, const Storage& yielded) {
      auto& constraint = constraints_[index];
      constraint.consistent &= yielded.consistent && initial.layout == yielded.layout &&
                               ExtentVectorsEqual(initial.strides, yielded.strides);
      constraint.shape_changes |= !ExtentVectorsEqual(initial.shape, yielded.shape);
      constraint.sliced |= initial.sliced || yielded.sliced;
      constraint.packed_nd &= initial.packed_nd && yielded.packed_nd;
      if (yielded.constraint) constraint.parents.push_back(*yielded.constraint);
    }

    static size_t TupleSize(const Storage& value) {
      return value.lazy ? value.lazy->size : (value.elements ? value.elements->size() : 0);
    }

    Storage TupleElement(const Storage& value, size_t index) {
      if (index >= TupleSize(value)) return {};
      auto element = TupleMetadata(value, index);
      if (outputs_) element.writes = outputs_->Element(value.writes, index);
      return element;
    }

    Storage TupleMetadata(const Storage& value, size_t index) {
      if (index >= TupleSize(value)) return {};
      if (!value.lazy) return (*value.elements)[index];
      auto& node = *value.lazy;
      if (auto found = node.projected.find(index); found != node.projected.end()) {
        return found->second;
      }
      // Publish the seeded element before following backedges, which can refer
      // to this tuple. Only projected paths acquire constraints; unused wide
      // carries cost O(1) per loop instead of copying every tensor leaf.
      auto seeded = SeedMetadata(TupleMetadata(node.initial, index), *node.span);
      node.projected.emplace(index, seeded);
      for (const auto& other : node.alternatives) {
        seeded = MergeMetadata(seeded, TupleMetadata(other, index), *node.span, true);
      }
      node.projected[index] = seeded;
      return seeded;
    }

    Storage SeedStorage(Storage value, const Span& span) {
      if (outputs_ && (value.lazy || value.elements || !value.strides.empty())) {
        auto seed = outputs_->NewValue();
        outputs_->Include(seed, value.writes);
        value.writes = seed;
      }
      return SeedMetadata(std::move(value), span);
    }

    Storage SeedMetadata(Storage value, const Span& span) {
      // Loop carries and helper formals may later receive a different scalar.
      value.scalar_value.reset();
      value.parameter = nullptr;
      if (value.elements || value.lazy) {
        auto node = std::make_unique<LazyTuple>();
        node->initial = value;
        node->size = TupleSize(value);
        node->span = &span;
        value.elements.reset();
        value.lazy = node.get();
        lazy_tuples_.push_back(std::move(node));
      } else if (!value.strides.empty()) {
        AddConstraint(value, span);
      }
      return value;
    }

    Storage MergeStorage(Storage value, const Storage& other, const Span& span, bool backedge = false) {
      if (outputs_ && value.writes != other.writes && (value.writes || other.writes)) {
        if (!backedge || !value.writes) {
          auto joined = outputs_->NewValue();
          outputs_->Include(joined, value.writes);
          value.writes = joined;
        }
        outputs_->Include(value.writes, other.writes);
      }
      return MergeMetadata(std::move(value), other, span, backedge);
    }

    Storage MergeMetadata(Storage value, const Storage& other, const Span& span, bool backedge) {
      if (value.parameter != other.parameter) value.parameter = nullptr;
      if (value.scalar_value && !AreExprsEqual(value.scalar_value, other.scalar_value)) {
        value.scalar_value.reset();
      }
      if (value.elements || value.lazy) {
        if ((value.lazy && value.lazy == other.lazy) ||
            (value.elements && value.elements == other.elements)) {
          return value;
        }
        if (!backedge || !value.lazy) value = SeedMetadata(value, span);
        auto& node = *value.lazy;
        node.alternatives.push_back(other);
        // Snapshot projected keys: following an alternative may lazily insert
        // another element into this same node during a cyclic backedge.
        std::vector<size_t> keys;
        keys.reserve(node.projected.size());
        for (const auto& [index, element] : node.projected) keys.push_back(index);
        for (auto index : keys) {
          auto element = node.projected.at(index);
          auto alternate = TupleMetadata(other, index);
          node.projected[index] = MergeMetadata(element, alternate, span, true);
        }
      } else if (!value.strides.empty()) {
        if (!backedge) AddConstraint(value, span);
        if (value.constraint) Constrain(*value.constraint, value, other);
        value.sliced |= other.sliced;
        value.packed_nd &= other.packed_nd;
      }
      return value;
    }

    ValueGroups YieldValues(const StmtPtr& body) {
      ValueGroups values;
      if (auto yield = transform_utils::GetLastYieldStmt(body)) {
        for (const auto& value : yield->value_) values.push_back(ResolveStorage(value));
      }
      return values;
    }

    ValueGroups SeedLoop(const std::vector<IterArgPtr>& iter_args, const Span& span) {
      ValueGroups initial;
      for (const auto& iter : iter_args) {
        auto init = ResolveStorage(iter->initValue_);
        auto scalar = init.scalar_value;
        auto& seed = initial.emplace_back(SeedStorage(std::move(init), span));
        if (scalar) {
          // The carry is symbolic inside the body. Only a direct axis proof can use
          // its initializer, after FinishLoop confirms an unchanged backedge.
          seed.scalar_value = std::make_shared<Var>(iter->name_hint_, iter->GetType(), iter->span_);
          scalar_carries_.emplace(seed.scalar_value, ScalarCarry{std::move(scalar)});
        }
      }
      // Resolve every initializer before binding any loop-local definitions.
      for (size_t i = 0; i < iter_args.size(); ++i) BindStorage(iter_args[i].get(), initial[i]);
      return initial;
    }

    void FinishLoop(ValueGroups& initial, const StmtPtr& body, const std::vector<VarPtr>& return_vars) {
      auto yielded = YieldValues(body);
      for (size_t i = 0; i < initial.size(); ++i) {
        const auto other = i < yielded.size() ? yielded[i] : Storage{};
        if (auto carry = scalar_carries_.find(initial[i].scalar_value); carry != scalar_carries_.end()) {
          carry->second.unchanged = other.scalar_value == initial[i].scalar_value;
        }
        initial[i] = MergeStorage(initial[i], other, body->span_, true);
        if (i < return_vars.size()) BindStorage(return_vars[i].get(), initial[i]);
      }
    }

    struct ReturnParams {
      std::vector<std::optional<size_t>> by_result;
      std::vector<bool> is_returned;
    };

    const ReturnParams& GetReturnParams(const FunctionPtr& callee) {
      auto [entry, inserted] = return_params_.try_emplace(callee.get());
      if (inserted) {
        auto& mapping = entry->second;
        mapping.by_result = return_lineage::ReturnedParamIndices(callee, program_);
        mapping.is_returned.resize(callee->params_.size());
        for (const auto& index : mapping.by_result) {
          if (index) mapping.is_returned[*index] = true;
        }
      }
      return entry->second;
    }

    std::vector<Storage> ResolveCallResults(const ExprPtr& expr) {
      auto call = transform_utils::AsCallOrSubmitView(expr);
      if (!call || !As<GlobalVar>(call->op_)) return {};
      auto found = functions_.find(call->op_->name_);
      if (found == functions_.end()) return {};
      const auto& callee = found->second;
      if (!incore_names_.count(callee->name_)) {
        AnalyzeCall(call->op_, call->args_, expr->span_, As<Submit>(expr) != nullptr);
      }
      auto returned = returned_storage_.find(callee->name_);
      const auto return_values = returned == returned_storage_.end() ? ValueGroups{} : returned->second;
      const bool generated_kernel = IsInCoreType(callee->func_type_) && !callee->HasAttr(kAttrExternalSource);
      const auto& param_indices = GetReturnParams(callee).by_result;
      // CallerSuppliedArg's prefix contract, computed once for all results.
      // Submit may leave runtime-allocated Out slots before the CommCtx suffix.
      const auto ctx = transform_utils::TrailingCommCtxParamCount(callee);
      const auto supplied = call->args_.size() >= ctx && call->args_.size() <= callee->params_.size()
                                ? call->args_.size() - ctx
                                : 0;
      std::optional<DimensionBindings> dims;
      auto extent = [&](const ExprPtr& dim) {
        return DispatchExtent(dim, *callee, call->args_, supplied, dims);
      };
      std::vector<Storage> results;
      for (size_t i = 0; i < callee->return_types_.size(); ++i) {
        Storage value;
        if (i < return_values.size()) {
          value = return_values[i];
        } else {
          auto type = expr->GetType();
          if (IsA<Submit>(expr) || callee->return_types_.size() > 1) {
            auto tuple = As<TupleType>(type);
            type = tuple && i < tuple->types_.size() ? tuple->types_[i] : nullptr;
          }
          const auto& formal = callee->return_types_[i];
          value = type && !IsA<UnknownType>(type) && type != formal ? StorageAtDefinition(type)
                                                                    : SnapshotType(formal, extent);
        }
        if (i < param_indices.size()) {
          const auto& param = param_indices[i];
          if (param) {
            if (auto storage =
                    ArgumentStorage(callee, call->args_, supplied, *param, As<Submit>(expr) != nullptr)) {
              const auto writes = value.writes;
              value = *storage;
              // After Pattern 2, a generated Out slot carries the addressing
              // used by the writer. Its backing allocation may have a wider
              // descriptor than the tensor just written. Alias returns (In/
              // InOut, Graph and opaque kernels) still carry the actual view.
              if (!outputs_ && generated_kernel && callee->param_directions_[*param] == ParamDirection::Out) {
                const auto formal = AsTensorTypeLike(callee->params_[*param]->GetType());
                if (formal && formal->tensor_view_) {
                  const auto& view = *formal->tensor_view_;
                  auto strides = view.stride;
                  for (auto& stride : strides) stride = extent(stride);
                  if (strides.empty() && view.layout == TensorLayout::DN) {
                    strides = tensor_view_semantics::BuildLogicalStridesFromLayout(value.shape, view.layout);
                  }
                  if ((view.layout == TensorLayout::ND || view.layout == TensorLayout::DN) &&
                      !strides.empty() && strides.size() == value.shape.size()) {
                    value.layout = view.layout;
                    value.strides = std::move(strides);
                    value.packed_nd = !value.sliced && value.layout == TensorLayout::ND &&
                                      ExtentVectorsEqual(value.strides,
                                                         tensor_view_semantics::BuildLogicalStridesFromLayout(
                                                             value.shape, value.layout));
                  }
                }
              }
              if (writes) value.writes = writes;
            }
            if (outputs_ && generated_kernel && callee->param_directions_[*param] == ParamDirection::Out &&
                AsTensorTypeLike(callee->params_[*param]->GetType())) {
              const auto producer = outputs_->Register(expr.get(), i);
              value.writes = outputs_->WrittenValue(producer);
              if (output_sites_.try_emplace(producer, OutputSite{expr, callee, *param, supplied, value})
                      .second) {
                const auto type = AsTensorTypeLike(callee->params_[*param]->GetType());
                const auto dynamic = [](const ExprPtr& dim) { return !As<ConstInt>(dim); };
                const auto& declared = type->tensor_view_;
                if (std::any_of(type->shape_.begin(), type->shape_.end(), dynamic) ||
                    (declared && std::any_of(declared->stride.begin(), declared->stride.end(), dynamic))) {
                  auto& dims = output_dimensions_[expr.get()];
                  if (!dims) dims = WrapperDimensions(*callee, call->args_, supplied);
                }
              }
            }
          }
        }
        if (outputs_ && !incore_names_.count(callee->name_)) {
          value.writes = outputs_->Invocation(expr.get(), i, value.writes);
        }
        results.push_back(std::move(value));
      }
      if (As<Submit>(expr)) results.emplace_back();  // TASK_ID has no tensor storage.
      return results;
    }

    // Snapshot scalar extents at their definition. In particular, dim(a, 1)
    // reads the descriptor bound to a here, even if a is reassigned later.
    ConstIntPtr ConstantExtent(const ExprPtr& expr) {
      if (auto value = As<ConstInt>(expr)) return value;
      if (auto found = storage_.find(AsVarLike(expr).get()); found != storage_.end()) {
        return As<ConstInt>(found->second.scalar_value);
      }
      if (auto binary = As<BinaryExpr>(expr)) {
        auto lhs = ConstantExtent(binary->left_);
        if (!lhs) return nullptr;
        auto rhs = ConstantExtent(binary->right_);
        return FoldExtentBinary(binary, lhs, rhs);
      }
      if (auto call = As<Call>(expr); call && IsOp(call, "tensor.dim") && call->args_.size() == 2) {
        auto dim = As<ConstInt>(call->args_[1]);
        auto tensor = ResolveStorage(call->args_[0]);
        // A window can clamp at runtime, and a later Graph caller or loop
        // backedge may supply a different shape.
        if (dim && dim->value_ >= 0 && static_cast<size_t>(dim->value_) < tensor.shape.size() &&
            !tensor.sliced && !tensor.constraint) {
          return As<ConstInt>(tensor.shape[dim->value_]);
        }
      }
      return nullptr;
    }

    ExprPtr NormalizeExtent(const ExprPtr& expr) {
      if (auto constant = ConstantExtent(expr)) return constant;
      if (auto var = AsVarLike(expr)) {
        const auto found = storage_.find(var.get());
        if (found != storage_.end() && found->second.scalar_value) return found->second.scalar_value;
        return var;
      }
      var_collectors::VarDefUseCollector symbols;
      symbols.VisitExpr(expr);
      std::unordered_map<const Var*, ExprPtr> values;
      for (const auto* var : symbols.var_uses_ordered) {
        const auto found = storage_.find(var);
        if (found != storage_.end() && found->second.scalar_value) {
          values.emplace(var, found->second.scalar_value);
        }
      }
      return values.empty() ? expr : transform_utils::Substitute(expr, values);
    }

    std::vector<ExprPtr> NormalizeExtents(std::vector<ExprPtr> values) {
      for (auto& value : values) value = NormalizeExtent(value);
      return values;
    }

    // A type describes a recipe, not a snapshot. Tuple leaves share the
    // same definition environment as the tuple itself.
    Storage SnapshotType(const TypePtr& type, const std::function<ExprPtr(const ExprPtr&)>& extent) {
      if (auto tuple = As<TupleType>(type)) {
        auto elements = std::make_shared<std::vector<Storage>>();
        elements->reserve(tuple->types_.size());
        for (const auto& element : tuple->types_) elements->push_back(SnapshotType(element, extent));
        Storage info;
        info.elements = std::move(elements);
        return info;
      }
      Storage info;
      auto tensor = AsTensorTypeLike(type);
      if (!tensor) return info;
      for (const auto& dim : tensor->shape_) info.shape.push_back(extent(dim));
      const auto& view = tensor->tensor_view_;
      info.layout = view ? view->layout : TensorLayout::ND;
      if (info.layout == TensorLayout::ND || info.layout == TensorLayout::DN) {
        auto packed = tensor_view_semantics::BuildLogicalStridesFromLayout(info.shape, info.layout);
        info.packed_nd = info.layout == TensorLayout::ND;
        if (view && !view->stride.empty()) {
          for (const auto& stride : view->stride) info.strides.push_back(extent(stride));
          info.packed_nd &= ExtentVectorsEqual(info.strides, packed);
        } else {
          info.strides = std::move(packed);
        }
      }
      return info;
    }

    Storage StorageAtDefinition(const TypePtr& type) {
      return SnapshotType(type, [this](const ExprPtr& dim) { return NormalizeExtent(dim); });
    }

    ExprPtr DispatchExtent(const ExprPtr& dim, const Function& callee, const std::vector<ExprPtr>& args,
                           size_t supplied, std::optional<DimensionBindings>& bindings) {
      if (IsA<ConstInt>(dim)) return dim;
      if (!bindings) bindings = WrapperDimensions(callee, args, supplied);
      // An omitted Out or uninferred result may have a private formal symbol.
      // Preserve unknownness rather than reading a stale binding from a prior call.
      var_collectors::VarDefUseCollector symbols;
      symbols.VisitExpr(dim);
      for (auto var : symbols.var_uses_ordered) {
        if (!bindings->values.count(var)) {
          bindings->values.emplace(var, std::make_shared<Var>(var->name_hint_, var->GetType(), var->span_));
        }
      }
      return FoldExtent(transform_utils::Substitute(dim, bindings->values));
    }

    Storage PackTuple(ValueGroups elements) {
      Storage tuple;
      if (outputs_) {
        for (size_t i = 0; i < elements.size(); ++i) {
          if (!elements[i].writes) continue;
          if (!tuple.writes) tuple.writes = outputs_->NewValue();
          outputs_->Include(outputs_->Element(tuple.writes, i), elements[i].writes);
        }
      }
      tuple.elements = std::make_shared<const ValueGroups>(std::move(elements));
      return tuple;
    }

    Storage ResolveStorage(const ExprPtr& expr) {
      if (auto found = storage_.find(AsVarLike(expr).get()); found != storage_.end()) {
        return found->second;
      }
      if (auto item = As<TupleGetItemExpr>(expr)) {
        auto tuple = ResolveStorage(item->tuple_);
        if (item->index_ >= 0 && static_cast<size_t>(item->index_) < TupleSize(tuple)) {
          return TupleElement(tuple, static_cast<size_t>(item->index_));
        }
      }
      if (auto tuple = As<MakeTuple>(expr)) {
        ValueGroups elements;
        elements.reserve(tuple->elements_.size());
        for (const auto& element : tuple->elements_) elements.push_back(ResolveStorage(element));
        return PackTuple(std::move(elements));
      }
      if (auto iter = As<IterArg>(expr)) return ResolveStorage(iter->initValue_);
      if (auto results = ResolveCallResults(expr); !results.empty()) {
        const auto call = As<Call>(expr);
        const auto found = call ? functions_.find(call->op_->name_) : functions_.end();
        if (found != functions_.end() && found->second->return_types_.size() == 1) return results.front();
        return PackTuple(std::move(results));
      }
      auto info = StorageAtDefinition(expr->GetType());
      if (As<ScalarType>(expr->GetType())) {
        info.scalar_value = ConstantExtent(expr);
        return info;
      }
      if (auto call = As<Call>(expr); call && IsOp(call, "tensor.slice")) {
        info = ResolveStorage(call->args_[0]);
        info.parameter = nullptr;  // The parent's scalar/axis proof does not describe a window.
        info.writes = 0;           // A partial result cannot select a whole output destination.
        info.sliced = true;
        const auto shape_type = As<TupleType>(call->args_[1]->GetType());
        INTERNAL_CHECK_SPAN(shape_type, call->span_) << "tensor.slice shape must have tuple type";
        const auto shape = NormalizeExtents(ExtractTupleElements(call->args_[1], shape_type->types_.size()));
        const auto dropped =
            ParseSliceDropDims(call->args_.size() > 4 ? call->args_[4] : nullptr, shape, "tensor.slice");
        const auto source = AsTensorTypeLike(call->args_[0]->GetType());
        INTERNAL_CHECK_SPAN(source, call->span_) << "tensor.slice source must have tensor type";
        const auto source_rank = source->shape_.size();
        const auto source_shape =
            info.shape.size() == source_rank ? info.shape : NormalizeExtents(source->shape_);
        // Match DeduceTensorSliceType: DN describes the trailing plane and
        // survives only a same-rank window that drops leading axes alone.
        bool trailing_plane_intact = shape.size() == source_rank && shape.size() - dropped.size() >= 2;
        for (auto axis : dropped) {
          if (axis < 0 || static_cast<size_t>(axis) + 2 >= source_rank) trailing_plane_intact = false;
        }
        if (!trailing_plane_intact) info.layout = TensorLayout::ND;
        // Rank-reinterpreting windows use the parent's trailing axes, matching
        // the existing InCore contract. Explicit drop_dims removes those axes.
        if (shape.size() <= info.strides.size()) {
          info.strides.erase(info.strides.begin(),
                             info.strides.end() - static_cast<std::ptrdiff_t>(shape.size()));
          info.strides = ApplyDropDims(info.strides, dropped);
        } else {
          info.strides.clear();
        }
        // Codegen clamps shapes to the source at runtime. A shifted or ragged
        // inner axis could therefore shrink while still inheriting the original
        // pitch. Only admit slabs retaining every inner extent at offset zero.
        const auto result = AsTensorTypeLike(expr->GetType());
        if (result) info.shape = NormalizeExtents(result->shape_);
        const auto offsets = ExtractTupleElements(call->args_[2], shape.size());
        bool seen_leading = false;
        bool full_inner_axes = shape.size() == source_rank && offsets.size() == source_rank;
        for (size_t axis = 0; full_inner_axes && axis < source_rank; ++axis) {
          if (!seen_leading) {
            seen_leading =
                std::find(dropped.begin(), dropped.end(), static_cast<int64_t>(axis)) == dropped.end();
            continue;
          }
          const auto offset = ConstantExtent(offsets[axis]);
          full_inner_axes = offset && offset->value_ == 0 && ExtentsEqual(shape[axis], source_shape[axis]);
        }
        info.packed_nd =
            info.packed_nd && full_inner_axes && result && info.layout == TensorLayout::ND &&
            ExtentVectorsEqual(info.strides, tensor_view_semantics::BuildLogicalStridesFromLayout(
                                                 info.shape, TensorLayout::ND));
        RecordInheritedPitch(info, call->span_);
      } else {
        if (auto call = As<Call>(expr)) {
          if (IsTensorMetadataView(call)) {
            auto source = ResolveStorage(call->args_[0]);
            auto tensor = AsTensorTypeLike(call->args_[0]->GetType());
            if (tensor && !source.strides.empty()) {
              const auto source_shape = source.shape.size() == tensor->shape_.size()
                                            ? source.shape
                                            : NormalizeExtents(tensor->shape_);
              auto view = tensor->tensor_view_.value_or(TensorView(std::vector<ExprPtr>{}, source.layout));
              view.layout = source.layout;
              view.stride = source.strides;
              // Shape-bearing ND views also lower to Tensor::reshape. Record
              // their constraints on the result for reachable kernel operands.
              const bool requires_packed_nd =
                  IsOp(call, "tensor.reshape") ||
                  (IsOp(call, "tensor.view") && call->args_.size() >= 2 && info.layout == TensorLayout::ND &&
                   (!tensor->tensor_view_ || tensor->tensor_view_->layout == TensorLayout::ND));
              if (requires_packed_nd &&
                  ((source.sliced && !source.packed_nd) || source.layout != TensorLayout::ND ||
                   !ExtentVectorsEqual(source.strides, tensor_view_semantics::BuildLogicalStridesFromLayout(
                                                           source_shape, TensorLayout::ND)))) {
                info.sliced = source.sliced;
                info.consistent = false;
                info.packed_nd = false;
                info.constraint = source.constraint;
                constraints_[AddConstraint(info, call->span_)].requires_packed_nd = true;
                return info;
              }
              auto args = call->args_;
              args[0] = std::make_shared<Var>("view_source", WithView(tensor, source_shape, std::move(view)),
                                              call->args_[0]->span_);
              auto inferred =
                  OpRegistry::GetInstance().Create(call->op_->name_, args, call->kwargs_, call->span_);
              info = StorageAtDefinition(inferred->GetType());
              info.sliced = source.sliced;
              // A transpose can turn DN back into packed ND. A window may
              // still clamp at runtime despite its nominal shape and strides.
              if (source.sliced) info.packed_nd &= source.packed_nd;
              info.consistent = source.consistent;
              info.constraint = source.constraint;
              if (requires_packed_nd && info.constraint) {
                auto& constraint = constraints_[AddConstraint(info, call->span_)];
                constraint.requires_packed_nd = true;
                constraint.uses_inherited_pitch = info.packed_nd;
              } else {
                RecordInheritedPitch(info, call->span_);
              }
              return info;
            }
          }
          if (auto index = ResultAliasedArgIndex(call)) {
            return ResolveStorage(call->args_[*index]);
          }
        }
      }
      return info;
    }

    std::optional<Storage> ArgumentStorage(const FunctionPtr& callee, const std::vector<ExprPtr>& args,
                                           size_t supplied, size_t index, bool submit) {
      if (index < supplied) return ResolveStorage(args[index]);
      if (!submit || callee->param_directions_[index] != ParamDirection::Out) return std::nullopt;
      auto tensor = AsTensorTypeLike(callee->params_[index]->GetType());
      std::optional<DimensionBindings> dims;
      auto extent = [&](const ExprPtr& dim) { return DispatchExtent(dim, *callee, args, supplied, dims); };
      if (!tensor) return SnapshotType(callee->params_[index]->GetType(), extent);
      // Synthesized outputs allocate shape/dtype only, hence packed row-major
      // storage regardless of an explicit view on the formal parameter.
      Storage value;
      for (const auto& dim : tensor->shape_) value.shape.push_back(extent(dim));
      value.packed_nd = true;
      value.strides = tensor_view_semantics::BuildLogicalStridesFromLayout(value.shape, TensorLayout::ND);
      value.sliced = tensor->tensor_view_ && (!tensor->tensor_view_->stride.empty() ||
                                              tensor->tensor_view_->layout != TensorLayout::ND);
      return value;
    }

    AxisProof* RequestAxis(const Storage& scalar, const Storage& tensor, size_t axis) {
      if (!scalar.parameter || !tensor.parameter || current_function_.empty()) return nullptr;
      const auto& caller = functions_.at(current_function_);
      const auto s = formal_slots_.at(scalar.parameter);
      const auto t = formal_slots_.at(tensor.parameter);
      if (s >= caller->params_.size() || t >= caller->params_.size() ||
          caller->params_[s].get() != scalar.parameter || caller->params_[t].get() != tensor.parameter) {
        return nullptr;
      }
      return &axis_proofs_[caller.get()][{s, t, axis}];
    }

    void CheckIncomingAxes(const Function& callee, const ValueGroups& actuals) {
      auto found = axis_proofs_.find(&callee);
      if (found == axis_proofs_.end()) return;
      for (auto& [key, proof] : found->second) {
        const auto [s, t, axis] = key;
        const auto& scalar = actuals[s];
        const auto& tensor = actuals[t];
        proof.observed = true;
        if (auto parent = RequestAxis(scalar, tensor, axis)) {
          proof.prerequisites.push_back(&parent->holds);
        } else {
          auto extent = scalar.scalar_value;
          if (auto carry = scalar_carries_.find(extent); carry != scalar_carries_.end() &&
                                                         axis < tensor.shape.size() &&
                                                         !ExtentsEqual(extent, tensor.shape[axis])) {
            extent = carry->second.initial;
            proof.prerequisites.push_back(&carry->second.unchanged);
          }
          proof.holds &= axis < tensor.shape.size() && ExtentsEqual(extent, tensor.shape[axis]);
          if (tensor.constraint) proof.stable_shapes.push_back(*tensor.constraint);
        }
      }
    }

    // Mirrors the generated wrapper: the first bare V, V +/- c, c +/- V or
    // nonzero constant multiple is the descriptor that actually supplies V.
    static const Var* InvertibleSymbol(const ExprPtr& dim) {
      if (auto var = As<Var>(dim)) return var.get();
      auto binary = As<BinaryExpr>(dim);
      if (!binary || (!IsA<Add>(dim) && !IsA<Sub>(dim) && !IsA<Mul>(dim))) return nullptr;
      auto var = As<Var>(binary->left_);
      auto c = As<ConstInt>(binary->right_);
      if (!var) {
        var = As<Var>(binary->right_);
        c = As<ConstInt>(binary->left_);
      }
      return c && (!IsA<Mul>(dim) || c->value_ != 0) ? var.get() : nullptr;
    }

    // The generated wrapper takes explicit scalar arguments first, then recovers
    // each remaining symbol from a tensor descriptor. Infer bindings per tensor:
    // two actuals with the same formal W must not independently select two Ws.
    DimensionBindings WrapperDimensions(const Function& callee, const std::vector<ExprPtr>& args,
                                        size_t supplied) {
      DimensionBindings bindings;
      std::vector<std::tuple<const Var*, ExprPtr, ExprPtr>> selected_axes;
      std::unordered_map<const Var*, std::vector<ExprPtr>> candidates;
      for (size_t i = 0; i < supplied; ++i) {
        if (As<ScalarType>(callee.params_[i]->GetType())) {
          bindings.values.emplace(callee.params_[i].get(), NormalizeExtent(args[i]));
          bindings.sources.emplace(callee.params_[i].get(), DimensionSource{i, std::nullopt});
        }
      }
      for (size_t i = 0; i < supplied; ++i) {
        const auto& formal = callee.params_[i];
        auto formal_type = AsTensorTypeLike(formal->GetType());
        if (!formal_type || std::all_of(formal_type->shape_.begin(), formal_type->shape_.end(),
                                        [](const auto& dim) { return As<ConstInt>(dim) != nullptr; })) {
          continue;
        }
        // A Graph formal is only an annotation; the runtime sees its caller's
        // descriptor. Use the resolved logical shape, excluding unrelated
        // metadata (strides and valid_shape cannot supply wrapper dimensions).
        auto actual = ResolveStorage(args[i]);
        auto signature = std::make_shared<TensorType>(formal_type->shape_, formal_type->dtype_);
        auto descriptor = std::make_shared<TensorType>(actual.shape, formal_type->dtype_);
        auto source = std::make_shared<Var>(formal->name_hint_, signature, formal->span_);
        auto value = std::make_shared<Var>(formal->name_hint_, descriptor, args[i]->span_);
        auto inferred = DeduceCallTypeBindings({source}, {value});
        var_collectors::VarDefUseCollector symbols;
        for (size_t axis = 0; axis < formal_type->shape_.size() && axis < actual.shape.size(); ++axis) {
          const auto& dim = formal_type->shape_[axis];
          symbols.VisitExpr(dim);
          if (auto symbol = As<Var>(dim);
              axis && symbol && bindings.values.count(symbol.get()) && actual.parameter) {
            const auto s = bindings.sources.at(symbol.get()).parameter;
            if (auto proof = RequestAxis(ResolveStorage(args[s]), actual, axis)) {
              bindings.scalar_axes[i].emplace_back(axis, proof);
            }
          }
          if (auto var = InvertibleSymbol(dim); var && !bindings.sources.count(var)) {
            selected_axes.emplace_back(var, dim, actual.shape[axis]);
            bindings.sources.emplace(var, DimensionSource{i, actual.constraint, IsA<Mul>(dim)});
          }
        }
        for (const auto* var : symbols.var_uses_ordered) {
          auto binding = inferred.find(var);
          if (binding == inferred.end()) continue;
          const auto& extent = binding->second;
          if (auto scalar = bindings.values.find(var); scalar != bindings.values.end()) {
            CHECK_SPAN(ProveValidExtentEqual(scalar->second, extent) != ProofResult::kFalse, args[i]->span_)
                << callee.name_ << ": explicit scalar dimension '" << var->name_hint_
                << "' disagrees with the tensor extent of '" << formal->name_hint_ << "'";
          } else {
            candidates[var].push_back(FoldExtent(extent));
          }
        }
      }
      for (const auto& [var, formula, actual_extent] : selected_axes) {
        if (IsA<Var>(formula)) {
          bindings.values.emplace(var, actual_extent);
          continue;
        }
        // A later bare axis can suggest N for 2*W = N+N, but cannot replace
        // the selected descriptor. Verify by substitution, never truncating.
        for (const auto& candidate : candidates[var]) {
          if (ExtentsEqual(FoldExtent(transform_utils::Substitute(formula, {{var, candidate}})),
                           actual_extent)) {
            bindings.values.emplace(var, candidate);
            break;
          }
        }
      }
      return bindings;
    }

    void RecordStaticSite(const Function& callee, size_t index, const TensorTypePtr& formal,
                          const Storage& info, const std::vector<ExprPtr>& args, size_t supplied,
                          std::optional<DimensionBindings>& dimensions,
                          std::optional<size_t> shape_constraint) {
      const auto& view = formal->tensor_view_;
      CHECK_SPAN(!view || view->layout == info.layout, *info.span)
          << callee.name_ << ": tensor argument disagrees with the parameter's explicit layout";
      // NZ / MX arguments have non-affine physical storage. The type verifier
      // and blocked-layout lowering own those contracts.
      if (info.layout != TensorLayout::ND && info.layout != TensorLayout::DN) return;
      auto instantiate = [&](const ExprPtr& expr) {
        if (As<ConstInt>(expr)) return expr;
        if (!dimensions) dimensions = WrapperDimensions(callee, args, supplied);
        return FoldExtent(transform_utils::Substitute(expr, dimensions->values));
      };
      auto shape = formal->shape_;
      for (auto& extent : shape) extent = instantiate(extent);
      std::vector<size_t> explicit_stride_sources;
      if (view && !view->stride.empty()) {
        var_collectors::VarDefUseCollector symbols;
        auto declared = view->stride;
        for (auto& stride : declared) {
          symbols.VisitExpr(stride);
          stride = instantiate(stride);
        }
        CHECK_SPAN(ExtentVectorsEqual(declared, info.strides), *info.span)
            << callee.name_ << ": tensor argument disagrees with the parameter's explicit physical strides";
        if (dimensions) {
          for (const auto* var : symbols.var_uses_ordered) {
            const auto source = dimensions->sources.find(var);
            if (source == dimensions->sources.end()) continue;
            const auto& constraint = source->second.constraint;
            if (constraint) explicit_stride_sources.push_back(*constraint);
          }
        }
      }
      const auto expected = tensor_view_semantics::BuildLogicalStridesFromLayout(shape, info.layout);
      auto compare = expected;
      std::vector<const AxisProof*> proofs;
      std::unordered_set<const Var*> proven_symbols;
      if (!view && info.parameter && info.packed_nd && info.layout == TensorLayout::ND && dimensions &&
          dimensions->scalar_axes.count(index) && shape.size() == info.shape.size() &&
          std::all_of(formal->shape_.begin(), formal->shape_.end(),
                      [](const auto& dim) { return IsA<Var>(dim) || IsA<ConstInt>(dim); })) {
        auto physical_shape = shape;
        for (const auto& [axis, proof] : dimensions->scalar_axes.at(index)) {
          physical_shape[axis] = info.shape[axis];
          proofs.push_back(proof);
          proven_symbols.insert(As<Var>(formal->shape_[axis]).get());
        }
        compare = tensor_view_semantics::BuildLogicalStridesFromLayout(physical_shape, info.layout);
      }
      const auto formal_packed =
          tensor_view_semantics::BuildLogicalStridesFromLayout(formal->shape_, info.layout);
      bool implicit = expected.size() == info.strides.size() && info.consistent;
      bool runtime_packed = implicit && AcceptsPackedND(view, formal_packed) && info.packed_nd;
      bool dynamic = false;
      bool used_dynamic_singleton = false;
      auto literal_singleton = [&](size_t axis) {
        auto extent = As<ConstInt>(formal->shape_[axis]);
        return extent && extent->value_ == 1;
      };
      auto singleton = [&](size_t axis) {
        auto a = As<ConstInt>(shape[axis]);
        auto b = axis < info.shape.size() ? As<ConstInt>(info.shape[axis]) : nullptr;
        return !view && a && b && a->value_ == 1 && b->value_ == 1;
      };
      auto use_singleton = [&](size_t axis) {
        const bool unused = singleton(axis);
        used_dynamic_singleton |= unused && !literal_singleton(axis);
        return unused;
      };
      var_collectors::VarDefUseCollector pitch_symbols;
      for (size_t axis = 0; implicit && axis < expected.size(); ++axis) {
        // Compare first so equal pitches retain their dynamic dimension and
        // source proofs, even on currently unused axes.
        if (!ExtentsEqual(compare[axis], info.strides[axis])) {
          implicit = use_singleton(axis);
          continue;
        }
        if (!As<ConstInt>(formal_packed[axis])) {
          dynamic = true;
          pitch_symbols.VisitExpr(formal_packed[axis]);
          // A shifted crop needs packed storage only for pitches that affect
          // an address. Unused axes use the same singleton proof as mismatches.
          if ((info.layout == TensorLayout::ND && !info.packed_nd) ||
              (info.layout == TensorLayout::DN && info.sliced)) {
            implicit = use_singleton(axis);
          }
        } else if (axis + 1 < expected.size()) {
          // Across an unresolved join, a fixed outer pitch cannot be derived
          // from packed storage alone.
          runtime_packed = false;
        }
      }
      bool singleton_row =
          !view && info.layout == TensorLayout::ND && !shape.empty() && shape.size() == info.shape.size();
      bool dynamic_singleton_row = false;
      for (size_t i = 0; singleton_row && i + 1 < shape.size(); ++i) {
        singleton_row = singleton(i);
        dynamic_singleton_row |= !literal_singleton(i);
      }
      StaticSite site{
          &callee,
          index,
          info,
          expected,
          {implicit, used_dynamic_singleton ? shape_constraint : std::nullopt},
          {implicit && (singleton_row || (dynamic && runtime_packed)),
           singleton_row && dynamic_singleton_row && !(dynamic && runtime_packed) ? shape_constraint
                                                                                  : std::nullopt},
          {},
          std::move(explicit_stride_sources),
          std::move(proofs),
          info.layout == TensorLayout::DN && dynamic};
      if (implicit && dimensions) {
        for (const auto* symbol : pitch_symbols.var_uses_ordered) {
          if (proven_symbols.count(symbol)) continue;
          auto binding = dimensions->sources.find(symbol);
          if (binding == dimensions->sources.end()) continue;
          const auto& [source, constraint, needs_exact_division] = binding->second;
          // Even the same descriptor cannot prove 2*(width/2) == width on a later odd width.
          if ((!needs_exact_division && source == index) || (!info.constraint && !constraint)) continue;
          const auto other = AsTensorTypeLike(callee.params_[source]->GetType());
          const bool same_axes =
              !needs_exact_division && other && ExtentVectorsEqual(formal->shape_, other->shape_);
          site.shared_dimensions.emplace_back(constraint, same_axes);
        }
      }
      static_sites_.push_back(std::move(site));
    }

    // Once backedges and Graph calls are known, a write into an assemble
    // destination replaces the temporary's storage. An independent output
    // keeps its actual allocation. Both use the same wrapper/ABI proof as In.
    void RecordOutputSites(const std::vector<bool>& pitch_conflict) {
      std::vector<bool> shape_changes(constraints_.size());
      for (size_t i = 0; i < constraints_.size(); ++i) shape_changes[i] = constraints_[i].shape_changes;
      outputs_->Propagate(pitch_conflict, shape_changes);
      for (const auto& entry : output_sites_) {
        const auto producer = entry.first;
        const auto& site = entry.second;
        const auto formal = AsTensorTypeLike(site.callee->params_[site.index]->GetType());
        if (formal->tensor_view_ && formal->tensor_view_->layout != TensorLayout::ND &&
            formal->tensor_view_->layout != TensorLayout::DN) {
          continue;
        }
        auto info = site.storage;
        info.span = &site.dispatch->span_;
        auto call = transform_utils::AsCallOrSubmitView(site.dispatch);
        auto record = [&](const Storage& storage) {
          RecordStaticSite(*site.callee, site.index, formal, storage, call->args_, site.supplied,
                           output_dimensions_[site.dispatch.get()], info.constraint);
        };
        if (const auto& required = outputs_->Required(producer)) {
          const bool source_shape_changes = info.constraint && constraints_[*info.constraint].shape_changes;
          const bool packed_dest = required->packed && !source_shape_changes;
          auto dest = info;
          dest.parameter = nullptr;  // Writes target the assemble parent, not the helper formal.
          dest.strides = required->strides;
          dest.layout = required->layout;
          dest.consistent = required->consistent;
          dest.packed_nd = packed_dest && required->layout == TensorLayout::ND;
          dest.sliced |= !packed_dest;
          dest.constraint.reset();
          record(dest);
          if (!outputs_->Standalone(producer)) continue;
        }
        // A return type may be instantiated from another argument. It cannot
        // establish the physical pitch of an independently allocated destination.
        record(info);
      }
    }

    using StaticConsensus = std::unordered_map<std::string, std::unordered_map<size_t, Consensus>>;

    StaticConsensus CollectStaticConsensus(const std::vector<bool>& pitch_conflict) {
      StaticConsensus result;
      for (const auto& site : static_sites_) {
        const auto& info = site.storage;
        bool implicit = site.implicit.Holds(constraints_);
        const size_t missing = constraints_.size();
        const size_t node = info.constraint.value_or(missing);
        const size_t group = node == missing ? 0 : constraints_[node].descriptor_group;
        const bool varying_pitch = node != missing && pitch_conflict[node];
        for (const auto* proof : site.scalar_axes) implicit &= proof->holds;
        if (!site.scalar_axes.empty() && node != missing) implicit &= constraints_[node].packed_nd;
        if (site.dynamic_dn && node != missing && constraints_[node].sliced) implicit = false;
        for (const auto& [source, same_axes] : site.shared_dimensions) {
          const size_t other = source.value_or(missing);
          const bool same_descriptor =
              same_axes && other != missing &&
              (other == node || (group && group == constraints_[other].descriptor_group));
          // A packed target can change width independently of the descriptor
          // providing W. The first invocation's matching width is insufficient.
          if (!same_descriptor &&
              (varying_pitch || (other != missing && constraints_[other].shape_changes))) {
            implicit = false;
          }
        }
        const bool runtime = implicit && site.runtime_packed.Holds(constraints_) &&
                             (node == missing || constraints_[node].packed_nd);
        if (node != missing) {
          (runtime ? descriptor_roots_ : constraint_roots_).push_back(node);
          implicit &= runtime || !pitch_conflict[node];
        }
        // A crop can retain the first physical pitch while narrowing W. The
        // descriptor supplying an explicit stride may belong to another input.
        if (!runtime) {
          for (const auto source : site.explicit_stride_sources) {
            CHECK_SPAN(!constraints_[source].shape_changes, *info.span)
                << site.callee->name_
                << ": tensor argument disagrees with the parameter's explicit physical strides";
          }
        }
        auto& slot = result[site.callee->name_].try_emplace(site.index, Consensus{&site}).first->second;
        slot.implicit &= implicit && slot.first->storage.layout == info.layout;
        slot.consistent &= info.consistent && !varying_pitch && slot.first->storage.layout == info.layout &&
                           ExtentVectorsEqual(slot.first->storage.strides, info.strides);
      }
      return result;
    }

    void ApplyStaticConsensus(const StaticConsensus& result) {
      // Report a dispatch in program order, independent of unordered map iteration.
      for (const auto& site : static_sites_) {
        const auto& name = site.callee->name_;
        const auto index = site.index;
        const auto& binding = result.at(name).at(index);
        if (binding.first != &site) continue;
        const auto& info = site.storage;
        const auto formal = AsTensorTypeLike(site.callee->params_[index]->GetType());
        if (binding.implicit) {
          if (!formal->tensor_view_ && info.layout != TensorLayout::ND) {
            result_[name][index] = {{}, info.layout};
          }
          continue;
        }
        CHECK_SPAN(binding.consistent, *info.span)
            << name << ": conflicting physical strides or layouts for tensor parameter '"
            << site.callee->params_[index]->name_hint_
            << "'; this parameter requires one consistent static stride "
               "and layout across all call sites; "
               "pass the full parent tensor with parent-relative indices or use @pl.jit.inline";
        CHECK_SPAN(!info.strides.empty() &&
                       std::all_of(info.strides.begin(), info.strides.end(),
                                   [](const auto& stride) { return As<ConstInt>(stride) != nullptr; }),
                   *info.span)
            << name << ": tensor parameter '" << site.callee->params_[index]->name_hint_
            << "' cannot prove that the " << (info.packed_nd ? "packed argument" : "argument")
            << "'s physical strides " << FormatShape(info.strides) << " match the wrapper's strides "
            << FormatShape(site.expected)
            << "; this call requires static physical strides. Pass the full "
               "parent tensor with parent-relative indices or use @pl.jit.inline";
        if (!formal->tensor_view_ || formal->tensor_view_->stride.empty()) {
          result_[name][index] = {info.strides, info.layout};
        }
      }
    }

    void AnalyzeCall(const OpPtr& op, const std::vector<ExprPtr>& args, const Span& span, bool submit) {
      if (!As<GlobalVar>(op)) return;
      auto found = functions_.find(op->name_);
      if (found == functions_.end()) return;
      const auto& callee = found->second;
      const auto& params = callee->params_;
      const auto ctx = transform_utils::TrailingCommCtxParamCount(callee);
      const auto supplied = args.size() >= ctx && args.size() <= params.size() ? args.size() - ctx : 0;
      if (!incore_names_.count(callee->name_)) {
        auto& bindings = caller_bindings_[callee->name_];
        ValueGroups actuals(params.size() - ctx);
        std::unordered_map<size_t, std::unordered_map<const Expr*, size_t>> groups;
        for (size_t i = 0; i < params.size() - ctx; ++i) {
          auto value = ArgumentStorage(callee, args, supplied, i, submit);
          if (!value) continue;
          auto [binding, inserted] = bindings.emplace(i, *value);
          if (inserted) {
            binding->second = SeedStorage(*value, span);
          } else {
            binding->second = MergeStorage(binding->second, *value, span, true);
          }
          if (i < supplied && binding->second.constraint) {
            auto& group = constraints_[*binding->second.constraint].descriptor_group;
            auto [entry, fresh] = groups[group].try_emplace(args[i].get(), next_descriptor_group_);
            if (fresh) ++next_descriptor_group_;
            group = entry->second;
          }
          actuals[i] = std::move(*value);
          if (i < supplied && IsA<ScalarType>(params[i]->GetType()) && !actuals[i].scalar_value) {
            actuals[i].scalar_value = NormalizeExtent(args[i]);
          }
        }
        // The first visit discovers exactly which pairs its consumers need.
        // Unwind before checking this edge; all later edges use the same keys.
        AnalyzeFunction(callee);
        CheckIncomingAxes(*callee, actuals);
        return;
      }
      if (outputs_) return;
      const bool external = callee->HasAttr(kAttrExternalSource);
      std::optional<DimensionBindings> dimensions;
      // Submit may allocate omitted Out slots before the CommCtx suffix.
      for (size_t i = 0; i < params.size() - ctx; ++i) {
        const bool is_out = callee->param_directions_[i] == ParamDirection::Out;
        // Pattern 2 owns generated, returned Out parameters, including writes
        // redirected to an assemble destination. Externals use their descriptor ABI.
        if (!external && is_out && GetReturnParams(callee).is_returned[i]) continue;
        auto tensor = AsTensorTypeLike(i < supplied ? args[i]->GetType() : params[i]->GetType());
        if (!tensor) continue;
        // Blocked layouts have their own legalization; their logical strides
        // are not affine physical strides at this point in the pipeline.
        const auto layout = tensor->tensor_view_ ? tensor->tensor_view_->layout : TensorLayout::ND;
        if (layout != TensorLayout::ND && layout != TensorLayout::DN) continue;
        auto value = ArgumentStorage(callee, args, supplied, i, submit);
        if (!value) continue;
        auto info = *value;
        info.span = &span;
        if (!external) {
          auto formal = AsTensorTypeLike(params[i]->GetType());
          if (formal && (!formal->tensor_view_ || formal->tensor_view_->layout == TensorLayout::ND ||
                         formal->tensor_view_->layout == TensorLayout::DN)) {
            RecordStaticSite(*callee, i, formal, info, args, supplied, dimensions, info.constraint);
          }
          continue;
        }
        if (info.constraint) external_roots_.push_back({callee.get(), i, *info.constraint});
        auto [binding, inserted] = external_bindings_[op->name_].emplace(i, info);
        if (!inserted) {
          binding->second.consistent &= binding->second.layout == info.layout &&
                                        ExtentVectorsEqual(binding->second.strides, info.strides);
          binding->second = MergeStorage(binding->second, info, span);
        }
      }
    }

    const ProgramPtr& program_;
    const std::unordered_set<std::string>& incore_names_;
    size_t next_descriptor_group_ = 1;
    std::vector<StaticSite> static_sites_;
    InputShapeMap result_;
    std::unordered_map<std::string, FunctionPtr> functions_;
    Bindings storage_;
    std::vector<UndoBindings> branch_undo_;
    std::unordered_map<const Var*, size_t> formal_slots_;
    std::unordered_map<ExprPtr, ScalarCarry> scalar_carries_;
    std::unordered_map<const Function*, std::map<std::tuple<size_t, size_t, size_t>, AxisProof>> axis_proofs_;
    std::vector<const Function*> helper_order_;
    std::unordered_map<std::string, std::unordered_map<size_t, Storage>> caller_bindings_;
    std::unordered_map<std::string, ValueGroups> returned_storage_;
    std::unordered_set<std::string> analyzing_;
    std::unordered_set<std::string> analyzed_;
    std::string current_function_;
    OutputDestinations* outputs_;
    std::unordered_map<size_t, OutputSite> output_sites_;
    std::unordered_map<const Expr*, std::optional<DimensionBindings>> output_dimensions_;
    std::unordered_map<std::string, std::unordered_map<size_t, Storage>> external_bindings_;
    std::unordered_map<const Function*, ReturnParams> return_params_;
    std::vector<std::unique_ptr<LazyTuple>> lazy_tuples_;
    std::vector<StrideConstraint> constraints_;
    std::vector<ExternalRoot> external_roots_;
    std::vector<size_t> constraint_roots_;
    std::vector<size_t> descriptor_roots_;
  };

  InputShapeMap Analyze(const ProgramPtr& program, const std::unordered_set<std::string>& incore_names,
                        OutputDestinations* outputs) {
    return_lineage::ScopedTraceCache trace_cache;
    SliceAnalyzer analyzer(program, incore_names, outputs);
    analyzer.AnalyzeFunctions();
    return analyzer.result();
  }

  class InParamSubstitutionMutator : public IRMutator {
   public:
    void AddSubstitution(const Var* old_ptr, const VarPtr& new_var) { subs_[old_ptr] = new_var; }

   protected:
    ExprPtr VisitExpr_(const IterArgPtr& op) override {
      if (auto it = subs_.find(op.get()); it != subs_.end()) {
        return it->second;
      }
      auto rewritten = As<IterArg>(IRMutator::VisitExpr_(op));
      if (structural_equal(op->GetType(), op->initValue_->GetType()) &&
          !structural_equal(rewritten->GetType(), rewritten->initValue_->GetType())) {
        rewritten = std::make_shared<IterArg>(op->name_hint_, rewritten->initValue_->GetType(),
                                              rewritten->initValue_, op->span_);
        subs_[op.get()] = rewritten;
      }
      return rewritten;
    }

    StmtPtr VisitStmt_(const ForStmtPtr& op) override {
      return RefineLoopResults(op, As<ForStmt>(IRMutator::VisitStmt_(op)));
    }

    StmtPtr VisitStmt_(const WhileStmtPtr& op) override {
      return RefineLoopResults(op, As<WhileStmt>(IRMutator::VisitStmt_(op)));
    }

    StmtPtr VisitStmt_(const IfStmtPtr& op) override {
      auto rewritten = As<IfStmt>(IRMutator::VisitStmt_(op));
      if (!op->else_body_ || !rewritten->else_body_ || op->return_vars_.empty()) return rewritten;
      auto old_then = transform_utils::GetLastYieldStmt(op->then_body_);
      auto old_else = transform_utils::GetLastYieldStmt(*op->else_body_);
      auto new_then = transform_utils::GetLastYieldStmt(rewritten->then_body_);
      auto new_else = transform_utils::GetLastYieldStmt(*rewritten->else_body_);
      if (!old_then || !old_else || !new_then || !new_else) return rewritten;
      auto result = MutableCopy(rewritten);
      for (size_t i = 0; i < op->return_vars_.size(); ++i) {
        if (i >= old_then->value_.size() || i >= old_else->value_.size() || i >= new_then->value_.size() ||
            i >= new_else->value_.size()) {
          break;
        }
        const auto& old_type = op->return_vars_[i]->GetType();
        if (!structural_equal(old_type, old_then->value_[i]->GetType()) ||
            !structural_equal(old_type, old_else->value_[i]->GetType())) {
          continue;
        }
        const auto& new_type = new_then->value_[i]->GetType();
        CHECK_SPAN(StorageTypesMatch(new_type, new_else->value_[i]->GetType()), op->span_)
            << "Kernel branch yields disagree after physical stride refinement";
        result->return_vars_[i] = RefineResult(op->return_vars_[i], result->return_vars_[i], new_type);
      }
      return result;
    }

    ExprPtr VisitExpr_(const CallPtr& op) override {
      auto call = As<Call>(IRMutator::VisitExpr_(op));
      if (call.get() != op.get() &&
          (ResultAliasedArgIndex(call) || (IsTensorMetadataView(call) || IsOp(call, "tensor.slice")))) {
        // Metadata views change shape/layout without being whole-value aliases.
        // Both kinds must infer from the refined operands, preserving attributes.
        if (IsOp(call, "tensor.reshape")) {
          auto tensor = AsTensorTypeLike(call->args_[0]->GetType());
          INTERNAL_CHECK_SPAN(tensor, call->span_) << "tensor.reshape source must have tensor type";
          const auto& view = tensor->tensor_view_;
          CHECK_SPAN(
              !view ||
                  (view->layout == TensorLayout::ND &&
                   (view->stride.empty() ||
                    ExtentVectorsEqual(view->stride, tensor_view_semantics::BuildLogicalStridesFromLayout(
                                                         tensor->shape_, TensorLayout::ND)))),
              call->span_)
              << "tensor.reshape requires packed ND storage after kernel parameter refinement";
        }
        auto inferred =
            OpRegistry::GetInstance().Create(call->op_->name_, call->args_, call->kwargs_, call->span_);
        return std::make_shared<Call>(call->op_, call->args_, call->kwargs_, call->attrs_,
                                      inferred->GetType(), call->span_);
      }
      return call;
    }

    ExprPtr VisitExpr_(const VarPtr& op) override {
      auto it = subs_.find(op.get());
      if (it != subs_.end()) return it->second;
      // The base mutator also remaps SSA results defined by a SIMT launch
      // when a rewritten storage argument changes their view type.
      return IRMutator::VisitExpr_(op);
    }

    StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
      return RetypeStrideRefinedAssignment(op, As<AssignStmt>(IRMutator::VisitStmt_(op)), subs_);
    }

   private:
    TypePtr EffectiveStorageType(const TypePtr& type) {
      if (auto found = effective_types_.find(type.get()); found != effective_types_.end()) {
        return found->second;
      }
      TypePtr result = type;
      if (auto tensor = AsTensorTypeLike(type)) {
        auto view = tensor->tensor_view_.value_or(TensorView(std::vector<ExprPtr>{}, TensorLayout::ND));
        if (view.stride.empty() && (view.layout == TensorLayout::ND || view.layout == TensorLayout::DN)) {
          view.stride = tensor_view_semantics::BuildLogicalStridesFromLayout(tensor->shape_, view.layout);
          result = WithView(tensor, tensor->shape_, std::move(view));
        }
      } else if (auto tuple = As<TupleType>(type)) {
        std::vector<TypePtr> elements;
        for (const auto& element : tuple->types_) elements.push_back(EffectiveStorageType(element));
        result = std::make_shared<TupleType>(std::move(elements));
      }
      effective_types_.emplace(type.get(), result);
      return result;
    }

    bool StorageTypesMatch(const TypePtr& a, const TypePtr& b) {
      return structural_equal(EffectiveStorageType(a), EffectiveStorageType(b));
    }

    VarPtr RefineResult(const VarPtr& original, const VarPtr& rewritten, const TypePtr& type) {
      if (structural_equal(rewritten->GetType(), type)) return rewritten;
      auto result = std::make_shared<Var>(original->name_hint_, type, original->span_);
      subs_[original.get()] = result;
      return result;
    }

    template <typename Loop>
    StmtPtr RefineLoopResults(const std::shared_ptr<const Loop>& original,
                              const std::shared_ptr<const Loop>& rewritten) {
      // The base visitor rewrites the body once using the refined IterArgs.
      // Only inspect its trailing yield; never rewalk a nested loop body.
      auto yield = transform_utils::GetLastYieldStmt(rewritten->body_);
      auto result = MutableCopy(rewritten);
      for (size_t i = 0; i < original->iter_args_.size(); ++i) {
        const auto& old_type = original->iter_args_[i]->GetType();
        const auto& new_type = rewritten->iter_args_[i]->GetType();
        if (structural_equal(old_type, new_type)) continue;
        if (yield && i < yield->value_.size()) {
          CHECK_SPAN(StorageTypesMatch(new_type, yield->value_[i]->GetType()), yield->span_)
              << "Kernel loop yield disagrees with its initializer after physical stride refinement";
        }
        if (i < original->return_vars_.size() &&
            structural_equal(original->return_vars_[i]->GetType(), old_type)) {
          result->return_vars_[i] =
              RefineResult(original->return_vars_[i], result->return_vars_[i], new_type);
        }
      }
      return result;
    }

    std::unordered_map<const Type*, TypePtr> effective_types_;
    std::unordered_map<const Var*, VarPtr> subs_;
  };

  void Apply(std::vector<FunctionPtr>& functions, const std::unordered_set<std::string>& incore_names,
             const InputShapeMap& input_shapes) {
    for (auto& func : functions) {
      if (!incore_names.count(func->name_)) continue;

      auto is_it = input_shapes.find(func->name_);
      if (is_it == input_shapes.end()) continue;
      const auto& param_idx_to_shape = is_it->second;

      bool changed = false;
      std::vector<VarPtr> new_params = func->params_;

      for (const auto& [param_idx, metadata] : param_idx_to_shape) {
        const auto tensor_type = AsTensorTypeLike(func->params_[param_idx]->GetType());
        const auto& declared = tensor_type->tensor_view_;
        CHECK_SPAN(!declared || declared->layout == metadata.layout, func->params_[param_idx]->span_)
            << "Tensor argument disagrees with the parameter's explicit layout";
        if (declared && !declared->stride.empty()) {
          CHECK_SPAN(ExtentVectorsEqual(declared->stride, metadata.dimensions),
                     func->params_[param_idx]->span_)
              << "Tensor argument disagrees with the parameter's explicit physical strides";
          continue;
        }
        auto view = declared.value_or(TensorView(std::vector<ExprPtr>{}, metadata.layout));
        view.layout = metadata.layout;
        view.stride = metadata.dimensions;
        const auto new_type = WithView(tensor_type, tensor_type->shape_, std::move(view));
        auto new_param = std::make_shared<Var>(func->params_[param_idx]->name_hint_, new_type,
                                               func->params_[param_idx]->span_);

        changed = true;
        new_params[param_idx] = new_param;
      }

      if (!changed) continue;

      InParamSubstitutionMutator mutator;
      for (size_t i = 0; i < func->params_.size(); ++i) {
        if (new_params[i].get() != func->params_[i].get()) {
          mutator.AddSubstitution(func->params_[i].get(), new_params[i]);
        }
      }
      // The common function visitor also remaps reference-valued attributes,
      // including external_return_params, through the same substitutions.
      func = mutator.VisitFunction(func);
    }
  }
};

ProgramPtr AssembleParentStridesOptimizer::Run(const ProgramPtr& program,
                                               const std::unordered_set<std::string>& stride_targets) {
  for (const auto& [symbol, func] : program->functions_) {
    if (stride_targets.count(func->name_) && !func->HasAttr(kAttrExternalSource) &&
        std::find(func->param_directions_.begin(), func->param_directions_.end(), ParamDirection::Out) !=
            func->param_directions_.end()) {
      OutputDestinations outputs;
      return SliceInputStridesOptimizer().Run(program, stride_targets, &outputs);
    }
  }
  return program;
}

}  // namespace

// ============================================================================
// Pass entry point
// ============================================================================

namespace pass {

Pass OptimizeOrchTensors() {
  auto pass_func = [](const ProgramPtr& program) -> ProgramPtr {
    std::unordered_set<std::string> incore_names;
    std::unordered_set<std::string> stride_targets;
    for (const auto& [gvar, func] : program->functions_) {
      if (IsInCoreType(func->func_type_)) stride_targets.insert(func->name_);
      if (func->func_type_ == FunctionType::InCore) {
        incore_names.insert(func->name_);
      }
    }

    // Pattern 1: Iter-arg reuse (may remove Out params)
    auto p1 = IterArgReuseOptimizer().Run(program, incore_names);

    // Pattern 2: Assemble parent strides (sees Pattern 1 results)
    auto p2 = AssembleParentStridesOptimizer().Run(p1, stride_targets);

    // Pattern 3: Assemble-loop rewrite (sees Pattern 2 results)
    auto p3 = AssembleLoopRewriter().Run(p2, incore_names);

    // Pattern 4: Physical input and unreturned output layouts for all device kernels.
    auto p4 = SliceInputStridesOptimizer().Run(p3, stride_targets);

    // Optional Pattern 5 module: default off unless a kernel explicitly opts in.
    if (!window_externalization::HasWindowizeEnabledFunction(p4)) return p4;
    return window_externalization::ApplyWindowExternalization(p4);
  };

  return CreateProgramPass(pass_func, "OptimizeOrchTensors", kOptimizeOrchTensorsProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
