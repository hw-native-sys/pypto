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

#include "pypto/codegen/pto/pto_codegen.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iomanip>
#include <ios>
#include <limits>
#include <locale>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_kernel_abi.h"
#include "pypto/backend/ascend/ascend_mx_spec.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/codegen/codegen_preconditions.h"
#include "pypto/codegen/distributed/comm_layout.h"
#include "pypto/codegen/gm_pipe_layout.h"
#include "pypto/codegen/pto/pto_type_utils.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/structural_comparison.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/cross_core_pipe.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/lifetime_analysis.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/multi_buffer_geometry.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/scalar_offset_facts.h"
#include "pypto/ir/transforms/utils/slot_index_qualification.h"
#include "pypto/ir/transforms/utils/tensor_view_semantics.h"
#include "pypto/ir/transforms/utils/tile_buf_signature.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/var_collectors.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "src/codegen/pto/pto_function_state.h"
#include "src/codegen/pto/pto_scalar_floor_div_mod_plan.h"
#include "src/codegen/pto/pto_tensor_view_plan.h"
#include "src/codegen/pto/pto_tile_storage_plan.h"

namespace pypto {
namespace codegen {

using ir::As;
using ir::AssignStmtPtr;
using ir::BinaryExprPtr;
using ir::CallPtr;
using ir::CommCtxType;
using ir::ControlFlowBodyPtr;
using ir::EvalStmtPtr;
using ir::ExprPtr;
using ir::ForStmtPtr;
using ir::FunctionPtr;
using ir::IfStmtPtr;
using ir::MemRefPtr;
using ir::ProgramPtr;
using ir::ScalarType;
using ir::StmtPtr;
using ir::TensorType;
using ir::TileType;
using ir::VarPtr;
using ir::WhileStmtPtr;

namespace transform_utils = ir::transform_utils;

namespace {

// MLIR accepts non-finite FloatAttrs as target-width IEEE bit patterns, not
// the "nan" / "inf" spellings produced by iostreams. ConstFloat stores a
// double even for narrower dtypes; preserve its sign and high payload bits.
std::string FormatFloatConstant(double value, DataType dtype) {
  std::ostringstream os;
  os.imbue(std::locale::classic());
  if (std::isfinite(value)) {
    os << std::scientific << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    return os.str();
  }

  CHECK(dtype == DataType::FP32 || dtype == DataType::FP16 || dtype == DataType::BF16)
      << "Non-finite floating-point constants require FP32, FP16, or BF16, got " << dtype.ToString();
  const unsigned fraction_bits = dtype == DataType::FP32 ? 23 : (dtype == DataType::FP16 ? 10 : 7);
  const unsigned exponent_bits = dtype == DataType::FP16 ? 5 : 8;
  const unsigned width = 1 + exponent_bits + fraction_bits;
  uint64_t source_bits;
  std::memcpy(&source_bits, &value, sizeof(source_bits));
  const uint64_t source_fraction = source_bits & ((uint64_t{1} << 52) - 1);
  uint64_t fraction = source_fraction >> (52 - fraction_bits);
  // A signaling NaN whose entire payload was truncated must remain NaN,
  // rather than acquiring the all-zero fraction encoding of infinity.
  if (source_fraction != 0 && fraction == 0) fraction = 1;
  const uint64_t bits = ((source_bits >> 63) << (width - 1)) |
                        (((uint64_t{1} << exponent_bits) - 1) << fraction_bits) | fraction;
  // Supported widths are 16 or 32 bits; setw takes a signed character count.
  os << "0x" << std::uppercase << std::hex << std::setfill('0') << std::setw(static_cast<int>(width / 4))
     << bits;
  return os.str();
}

// Check Tile view provenance before allocation and phi handles erase it.
// Each worklist visits an alias edge at most once (O(N log N) with ordered
// lookups), including loop backedges.
class TileProvenanceChecker : public ir::IRVisitor {
 public:
  void Check(const StmtPtr& body) {
    VisitStmt(body);
    if (!launches_.empty() || !peer_writebacks_.empty()) Propagate(views_);
    for (const auto& launch : launches_) {
      for (const auto& arg : launch->args_) {
        if (!As<TileType>(arg->GetType())) continue;
        const auto var = ir::AsVarLike(arg);
        CHECK_SPAN(var && !views_.count(var.get()), launch->span_)
            << "SIMT cannot borrow a Tile view with unproven physical strides; "
               "materialize the window with tile.extract before launching";
      }
    }
    if (!peer_writebacks_.empty()) Propagate(non_packed_slices_);
    for (const auto& fixpipe_call : peer_writebacks_) {
      const auto mailbox = ir::AsVarLike(fixpipe_call->args_[1]);
      const auto tile = As<TileType>(fixpipe_call->args_[1]->GetType());
      const auto layout = ir::tile_view_semantics::GetEffectiveTileView(*tile);
      // Row-pitch proofs below apply to ND. For other layouts a declared
      // mailbox owns its pitch; an affine slice cannot establish an NZ panel
      // or DN column pitch after reshape/drop_dims has erased the layout.
      CHECK_SPAN(layout.blayout == ir::TileLayout::row_major || (mailbox && !views_.count(mailbox.get())),
                 fixpipe_call->span_)
          << "DN and NZ peer writes require the contiguous mailbox parent";
      CHECK_SPAN(mailbox && !non_packed_slices_.count(mailbox.get()), fixpipe_call->span_)
          << "Single-lane tpush_to_aiv requires a contiguous destination with its full physical row pitch";
    }
  }

 protected:
  // Only statements define edges. Do not recursively revisit IterArg init
  // chains or type expressions at every use of a value.
  void VisitExpr(const ExprPtr&) override {}

  void VisitStmt_(const AssignStmtPtr& op) override {
    const auto call = As<ir::Call>(op->value_);
    // Binding the result of a side-effecting writeback gives it UnknownType.
    RecordPeerWriteback(call);
    const auto tile_type = As<TileType>(op->var_->GetType());
    if (!tile_type) return;
    if (call) {
      // YieldFixup may insert tile.move into the canonical branch storage;
      // it is not proof of an independent dense allocation. The other ops
      // update input 0 and keep that destination's physical pitch.
      if ((ir::IsOp(call, "tile.move") && call->args_.size() == 1) || ir::IsOp(call, "tile.set_validshape") ||
          ir::IsOp(call, "tile.assemble")) {
        AddEdge(call->args_[0], op->var_);
        return;
      }
      if (ir::op_predicates::IsBufferAliasingViewOp(call->op_->name_)) {
        views_.insert(op->var_.get());
      }
      if (ir::IsOp(call, "tile.slice")) {
        const auto src_type = As<TileType>(call->args_[0]->GetType());
        const auto src_cols =
            src_type && src_type->shape_.size() == 2 ? As<ir::ConstInt>(src_type->shape_[1]) : nullptr;
        const auto slice_shape = As<ir::MakeTuple>(call->args_[1]);
        const bool is_matrix_slice = slice_shape && slice_shape->elements_.size() == 2;
        const auto slice_rows = is_matrix_slice ? As<ir::ConstInt>(slice_shape->elements_[0]) : nullptr;
        const auto slice_cols = is_matrix_slice ? As<ir::ConstInt>(slice_shape->elements_[1]) : nullptr;
        // Use the physical window before drop_dims can turn a column into a
        // logical row. Only one physical row can be cropped without a gap.
        const bool contiguous =
            (slice_rows && slice_rows->value_ == 1) ||
            (src_cols && slice_cols && src_cols->value_ > 0 && src_cols->value_ == slice_cols->value_);
        if (!contiguous) {
          non_packed_slices_.insert(op->var_.get());
        }
      }
    }
    if (auto source = ir::op_predicates::GetBufferAliasSource(op->value_)) AddEdge(source, op->var_);
  }

  void VisitStmt_(const EvalStmtPtr& op) override { RecordPeerWriteback(As<ir::Call>(op->expr_)); }

  void VisitStmt_(const IfStmtPtr& op) override {
    yield_targets_.push_back(op->return_vars_);
    IRVisitor::VisitStmt_(op);
    yield_targets_.pop_back();
  }

  void VisitStmt_(const ForStmtPtr& op) override { VisitLoop(op); }
  void VisitStmt_(const WhileStmtPtr& op) override { VisitLoop(op); }

  void VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    VisitStmt(op->stmts_);
    if (op->yield_values_.empty()) return;
    if (yield_targets_.empty()) return;
    const auto& targets = yield_targets_.back();
    INTERNAL_CHECK_SPAN(op->yield_values_.size() == targets.size(), op->yield_span_)
        << "Internal error: Tile provenance yield arity mismatch";
    for (size_t i = 0; i < targets.size(); ++i) AddEdge(op->yield_values_[i], targets[i]);
  }

  void VisitStmt_(const ir::SimtLaunchStmtPtr& op) override {
    launches_.push_back(op);
    for (size_t i = 0; i < op->results_.size(); ++i) {
      AddEdge(op->args_[op->result_param_indices_[i]], op->results_[i]);
    }
  }

 private:
  void RecordPeerWriteback(const CallPtr& call) {
    if (call && ir::IsOp(call, "tile.tpush_to_aiv_direct")) {
      peer_writebacks_.push_back(call);
    }
  }

  void Propagate(std::set<const ir::Var*>& values) const {
    std::vector<const ir::Var*> worklist(values.begin(), values.end());
    for (size_t i = 0; i < worklist.size(); ++i) {
      const auto users = users_.find(worklist[i]);
      if (users == users_.end()) continue;
      for (const auto* user : users->second) {
        if (values.insert(user).second) worklist.push_back(user);
      }
    }
  }

  void AddEdge(const ExprPtr& source, const VarPtr& target) {
    if (!As<TileType>(target->GetType())) return;
    const auto var = ir::AsVarLike(source);
    INTERNAL_CHECK_SPAN(var, target->span_) << "Internal error: Tile storage source must be a Var";
    users_[var.get()].push_back(target.get());
  }

  template <typename LoopPtr>
  void VisitLoop(const LoopPtr& op) {
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      AddEdge(op->iter_args_[i]->initValue_, op->iter_args_[i]);
      AddEdge(op->iter_args_[i], op->return_vars_[i]);
    }
    yield_targets_.emplace_back(op->iter_args_.begin(), op->iter_args_.end());
    IRVisitor::VisitStmt_(op);
    yield_targets_.pop_back();
  }

  std::map<const ir::Var*, std::vector<const ir::Var*>> users_;
  std::set<const ir::Var*> views_;
  std::set<const ir::Var*> non_packed_slices_;
  std::vector<std::vector<VarPtr>> yield_targets_;
  std::vector<ir::SimtLaunchStmtPtr> launches_;
  std::vector<CallPtr> peer_writebacks_;
};

// Implemented by the generated kernel wrapper rather than by PTO MLIR. Keep
// this name reserved in modules that use deferred completion so a user kernel
// cannot silently collide with the private adapter declaration.
constexpr const char* kDeferredCompletionAdapterName = "pypto_register_counter_completion";

// Escape a source path for an MLIR `"..."` string literal. A path is an
// arbitrary OS byte string — on POSIX every byte except `/` and NUL is legal, so
// a quote, a backslash, or a raw control character in one must not be able to
// break the module. MLIR's lexer accepts `\\`, `\"`, `\n`, `\t` and `\xx` hex
// escapes, and rejects an unescaped control character inside a literal, so
// anything outside printable ASCII is emitted as a hex escape.
std::string EscapeMlirString(const std::string& str) {
  static constexpr char kHexDigits[] = "0123456789ABCDEF";
  std::string escaped;
  escaped.reserve(str.size());
  for (char c : str) {
    const auto byte = static_cast<unsigned char>(c);
    if (c == '\\' || c == '"') {
      escaped.push_back('\\');
      escaped.push_back(c);
    } else if (c == '\n') {
      escaped += "\\n";
    } else if (c == '\t') {
      escaped += "\\t";
    } else if (byte < 0x20 || byte == 0x7F) {
      escaped += "\\";
      escaped.push_back(kHexDigits[byte >> 4]);
      escaped.push_back(kHexDigits[byte & 0x0F]);
    } else {
      escaped.push_back(c);
    }
  }
  return escaped;
}

// Parameter setup belongs to the function prologue; a frontend may only
// have a source location for the individual parameter.
const ir::Span* ParameterPrologueSpan(const ir::Function& function, const ir::Var& parameter) {
  const auto& span = function.span_;
  return span.is_valid() && !span.filename_.empty() ? &span : &parameter.span_;
}

// True when `inner` is a source range nested inside `outer` — the invariant a
// sub-expression's span satisfies with respect to its enclosing statement's span.
//
// This is what rejects a Call span that a pass overwrote with a coarser one.
// ConvertTensorToTileOps rebuilds every tile op it synthesizes with the enclosing
// *function*'s span (convert_tensor_to_tile_ops_pass.cpp), which begins before the
// statement and therefore fails containment — so the statement's own span, which
// that rewrite preserved, is kept instead.
bool SpanContains(const ir::Span* outer, const ir::Span& inner) {
  if (!inner.is_valid() || inner.filename_.empty()) return false;
  // No usable enclosing span means nothing contradicts the inner one.
  if (outer == nullptr || !outer->is_valid() || outer->filename_.empty()) return true;
  if (outer->filename_ != inner.filename_) return false;
  // An unknown end line (-1) degenerates to a single-line range at the start.
  const int outer_end = outer->end_line_ > 0 ? outer->end_line_ : outer->begin_line_;
  const int inner_end = inner.end_line_ > 0 ? inner.end_line_ : inner.begin_line_;
  // Both ends must sit inside the statement. Checking only the start would accept
  // a rebuilt span that begins within the statement but runs past its last line,
  // which is exactly the untrustworthy case this predicate exists to reject.
  return inner.begin_line_ >= outer->begin_line_ && inner_end <= outer_end;
}

// Base Ptrs of tile phis — an `IfStmt` / `ForStmt` / `WhileStmt` return var, or a
// loop-carried iter_arg. Under the PTOAS planner those take a handle declared in
// the function head (see pto_control_flow_codegen.cpp), which a per-use
// `pto.multi_tile_get` cannot supply: a runtime slot index is not in scope there.
// An allocation whose slots feed one is therefore rejected, not degraded.
class TilePhiBaseCollector : public ir::IRVisitor {
 public:
  std::set<const ir::Var*> bases;

  void VisitStmt_(const ir::IfStmtPtr& op) override {
    Record(op->return_vars_);
    ir::IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ir::ForStmtPtr& op) override {
    Record(op->return_vars_);
    Record(op->iter_args_);
    ir::IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const ir::WhileStmtPtr& op) override {
    Record(op->return_vars_);
    Record(op->iter_args_);
    ir::IRVisitor::VisitStmt_(op);
  }

 private:
  template <typename VarLikePtr>
  void Record(const std::vector<VarLikePtr>& vars) {
    for (const auto& var : vars) {
      if (!var) continue;
      auto tile_type = ir::GetTileTypeWithMemRef(var->GetType());
      if (!tile_type) continue;
      bases.insert(ir::GetDefinedMemRef(tile_type)->base_.get());
    }
  }
};

// Allocations with two or more slots selected inside one loop body.
//
// ptoas synchronizes such a body from the slot expressions, and has gotten two
// forms of it wrong:
//
// - Two slots filled and read in the same iteration. ptoas <= 0.55 guarded only
//   the FIRST `multi_tile_get` of an iteration, leaving the other load unguarded
//   against the next iteration's write — measured silently wrong on device with
//   ptoas 0.54 (hw-native-sys/PTOAS#1118). Fixed in 0.56, which guards the body
//   with one static event for the whole region: correct, but with none of the
//   per-slot overlap the region form exists for.
// - The prefetch: slot 0 filled before the loop, then each iteration fills slot
//   (i+1)%2 while reading slot i%2. ptoas <= 0.62 primes and drains both slots'
//   events as for a one-slot rotation, which is off by one here — wrong data for
//   an even trip count, a device hang for an odd one (hw-native-sys/PTOAS#1519).
//   0.63 fixed it; 0.64 and 0.65 prime both slots again and fail on device the
//   same two ways.
//
// Two unconditional full writes to complementary slots have no loop-carried
// payload when each loop fills its own slots before use and neither escapes
// through a phi. Keep read-only bindings, preloads and predication guarded.
class CoLiveSlotCollector : public ir::IRVisitor {
 public:
  std::set<const ir::Var*> bases;  ///< Allocations with >= 2 slots live in one loop body
  std::set<const ir::Var*> may_read_previous_iteration;

  void VisitStmt_(const ir::ForStmtPtr& op) override { VisitLoop(op, op.get()); }
  void VisitStmt_(const ir::WhileStmtPtr& op) override { VisitLoop(op, nullptr); }

  void VisitStmt_(const ir::IfStmtPtr& op) override {
    ++branch_depth_;
    ir::IRVisitor::VisitStmt_(op);
    --branch_depth_;
  }

  void VisitStmt_(const ir::AssignStmtPtr& op) override {
    if (auto tile_type = ir::GetTileTypeWithMemRef(op->var_->GetType())) {
      const auto memref = ir::GetDefinedMemRef(tile_type);
      if (memref->slot_count_ > 1 && memref->slot_index_.value_or(nullptr)) {
        const auto* base = memref->base_.get();
        if (loop_depth_ > 0 && !per_loop_seen_.insert(base).second) bases.insert(base);
        const auto call = As<ir::Call>(op->value_);
        const auto phase = FreshWritePhase(tile_type, *memref, call);
        if (!phase || !per_loop_writes_.emplace(base, *phase).second) {
          may_read_previous_iteration.insert(base);
        }
      }
    }
    ir::IRVisitor::VisitStmt_(op);
  }

 private:
  [[nodiscard]] std::optional<unsigned> FreshWritePhase(const ir::TileTypePtr& tile, const ir::MemRef& memref,
                                                        const ir::CallPtr& call) const {
    if (!loop_ || loop_depth_ != 1 || branch_depth_ || memref.slot_count_ != 2 || !call ||
        !(ir::IsOp(call, "tile.load") || ir::IsOp(call, "tile.matmul")) ||
        !ir::PhysicalShapesEqual(tile->shape_, ir::GetValidShape(tile))) {
      return std::nullopt;
    }
    const auto index = memref.slot_index_.value_or(nullptr);
    // The simplifier drops i % 2 when the loop bounds already imply it.
    // CanonicalSlotCollector checks those bounds before the region is emitted.
    if (index.get() == loop_->loop_var_.get()) return 0;
    const auto mod = As<ir::FloorMod>(index);
    if (!mod || ir::transform_utils::EvalConstInt(mod->right_) != 2) return std::nullopt;
    if (mod->left_.get() == loop_->loop_var_.get()) return 0;
    const auto add = As<ir::Add>(mod->left_);
    if (add && add->left_.get() == loop_->loop_var_.get() &&
        ir::transform_utils::EvalConstInt(add->right_) == 1) {
      return 1;
    }
    return std::nullopt;
  }

  template <typename LoopPtr>
  void VisitLoop(const LoopPtr& op, const ir::ForStmt* loop) {
    // Each loop body counts on its own: two slots in *sibling* loops are never
    // live together, and a nested loop's own body is the iteration that matters.
    auto saved = std::exchange(per_loop_seen_, {});
    auto saved_writes = std::exchange(per_loop_writes_, {});
    const auto* previous = loop_;
    loop_ = loop;
    ++loop_depth_;
    ir::IRVisitor::VisitStmt_(op);
    --loop_depth_;
    loop_ = previous;
    per_loop_seen_ = std::move(saved);
    per_loop_writes_ = std::move(saved_writes);
  }

  int loop_depth_ = 0;
  int branch_depth_ = 0;
  const ir::ForStmt* loop_ = nullptr;
  std::set<std::pair<const ir::Var*, unsigned>> per_loop_writes_;
  std::set<const ir::Var*> per_loop_seen_;
};

// Power-of-two periods preserve distinct residues across integer wraparound.
bool DisjointRotatingSlots(const MemRefPtr& a, const MemRefPtr& b,
                           const std::unordered_map<const ir::Var*, ExprPtr>& index_defs) {
  if (!a->slot_index_ || !b->slot_index_ || a->base_ != b->base_ || a->size_ != b->size_ ||
      a->slot_count_ != b->slot_count_) {
    return false;
  }
  const auto base = FixedMultiBufferBase(a);
  if (!base || base != FixedMultiBufferBase(b)) return false;
  const auto lhs = As<ir::FloorMod>(transform_utils::Substitute(*a->slot_index_, index_defs));
  const auto rhs = As<ir::FloorMod>(transform_utils::Substitute(*b->slot_index_, index_defs));
  if (!lhs || !rhs) return false;
  const auto period = As<ir::ConstInt>(lhs->right_);
  if (!period || period->value_ <= 1 || (period->value_ & (period->value_ - 1)) != 0 ||
      static_cast<uint64_t>(period->value_) > a->slot_count_ ||
      !ir::AreExprsEqual(lhs->right_, rhs->right_)) {
    return false;
  }
  auto difference = std::make_shared<ir::Sub>(lhs->left_, rhs->left_, DataType::INDEX, a->span_);
  const auto delta = As<ir::ConstInt>(ir::arith::Analyzer().Simplify(difference));
  return delta && delta->value_ % period->value_ != 0;
}

TileTypeComponents SlotTileComponents(const ir::TileTypePtr& tile_type, const std::string& dtype,
                                      bool addressed) {
  auto c = ExtractTileTypeInfo(*tile_type, dtype);

  if (!addressed) return c;
  // Static zero has no PTO-ISA GetValidRow/GetValidCol overload. A dynamic
  // view is initialized explicitly by its emitter, including the all-zero
  // replay marker; a default-constructed reshape alone does not initialize it.
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile_type);
  const auto& valid = view.valid_shape;
  const bool empty = ir::tile_view_semantics::HasZeroValidExtent(valid);
  if (!empty) {
    if (valid.size() == 1) {
      // Match ComputeAllocTileFields / ExtractTileTypeInfo: a 1-D valid_shape
      // maps to rows=1, cols=shape[0]. Keep positive constant views static,
      // including the implicit row, without a runtime metadata update.
      if (auto v_col = As<ir::ConstInt>(valid[0])) {
        c.v_row = 1;
        c.v_col = v_col->value_;
        c.v_row_dynamic = false;
        c.v_col_dynamic = false;
      }
    } else if (valid.size() >= 2) {
      auto v_row = As<ir::ConstInt>(valid[0]);
      auto v_col = As<ir::ConstInt>(valid[1]);
      if (v_row && v_col) {
        c.v_row = v_row->value_;
        c.v_col = v_col->value_;
        c.v_row_dynamic = false;
        c.v_col_dynamic = false;
      }
    }
  }
  return c;
}

// Compare what the backend can represent without rendering PTO types. The
// payload of a dynamic valid dimension is supplied by a constructor operand.
auto SlotLayoutKey(const TileTypeComponents& c) {
  return std::make_tuple(c.dtype_str, c.rows, c.cols, c.blayout, c.slayout, c.fractal, c.pad, c.compact,
                         c.v_row_dynamic, c.v_row_dynamic ? 0 : c.v_row, c.v_col_dynamic,
                         c.v_col_dynamic ? 0 : c.v_col);
}

bool IsSameDimExpr(const ExprPtr& lhs, const ExprPtr& rhs) {
  if (lhs == rhs) {
    return true;
  }
  auto lhs_const = As<ir::ConstInt>(lhs);
  auto rhs_const = As<ir::ConstInt>(rhs);
  return lhs_const && rhs_const && lhs_const->value_ == rhs_const->value_;
}

// Extract the (row, col) valid_shape expressions from a TileType's tile_view.
// Returns nullptr for a dimension when it is missing or is a ConstInt (static).
// Non-ConstInt expressions (Var, Call, BinaryOp, ...) flow through as dynamic
// and must be lowered to MLIR via GetExprAsCode at the call site.
std::pair<ExprPtr, ExprPtr> GetTileValidShapeExprs(const std::shared_ptr<const ir::TileType>& tile_type) {
  ExprPtr valid_row_expr;
  ExprPtr valid_col_expr;
  if (!tile_type) {
    return {valid_row_expr, valid_col_expr};
  }

  const auto& optional_tile_view = tile_type->tile_view_;
  if (!optional_tile_view) {
    return {valid_row_expr, valid_col_expr};
  }

  const auto& tile_view = *optional_tile_view;
  if (tile_view.valid_shape.size() >= 1 && tile_view.valid_shape[0] &&
      !As<ir::ConstInt>(tile_view.valid_shape[0])) {
    valid_row_expr = tile_view.valid_shape[0];
  }
  if (tile_view.valid_shape.size() >= 2 && tile_view.valid_shape[1] &&
      !As<ir::ConstInt>(tile_view.valid_shape[1])) {
    valid_col_expr = tile_view.valid_shape[1];
  }
  return {valid_row_expr, valid_col_expr};
}

bool HasDynamicTileValidShape(const std::shared_ptr<const ir::TileType>& tile_type) {
  auto [valid_row_expr, valid_col_expr] = GetTileValidShapeExprs(tile_type);
  return valid_row_expr || valid_col_expr;
}

// Collect Vars referenced by a shape expression in first-seen order (for trailing
// %argN: index in MLIR). Single source of truth: both the in-translation-unit
// caller ``CollectTensorShapeDynVars`` (driving the trailing index params on the
// emitted ``func.func`` signature) and the Python kernel-wrapper codegen
// (recovering a Var from runtime ``tensor->shapes[]`` inside
// ``_generate_arg_unpacking`` in python/pypto/backend/pto_backend.py) go through
// this walker. The Python side reaches it via the public ``CollectVarsFromShapeExpr``
// wrapper exposed through the codegen nanobind binding
// ``collect_vars_from_shape_expr``. There is no Python-side mirror to keep in sync.
//
// Dedup key: raw ``Var*`` is sound here because the IR holds the canonical
// shared_ptr graph (each Var has exactly one address).
//
// Unknown node kinds fail loudly: silently skipping them would recreate the
// very bug this function exists to fix (lost dynamic-dim params in the kernel
// signature) the next time a new Expr subclass is introduced in shapes.
void CollectVarsFromShapeExprImpl(const ExprPtr& expr, std::set<const ir::Var*>& seen,
                                  std::vector<VarPtr>& out) {
  if (!expr) {
    return;
  }
  if (auto var = ir::AsVarLike(expr)) {
    if (seen.insert(var.get()).second) {
      out.push_back(var);
    }
    return;
  }
  if (auto binary = As<ir::BinaryExpr>(expr)) {
    CollectVarsFromShapeExprImpl(binary->left_, seen, out);
    CollectVarsFromShapeExprImpl(binary->right_, seen, out);
    return;
  }
  if (auto unary = As<ir::UnaryExpr>(expr)) {
    CollectVarsFromShapeExprImpl(unary->operand_, seen, out);
    return;
  }
  if (auto call = As<ir::Call>(expr)) {
    if (ir::IsOp(call, "tensor.dim")) {
      INTERNAL_CHECK_SPAN(call->args_.size() == 2, call->span_) << "tensor.dim requires a tensor and an axis";
      auto tensor = ir::AsTensorTypeLike(call->args_[0]->GetType());
      auto axis_expr = As<ir::ConstInt>(call->args_[1]);
      INTERNAL_CHECK_SPAN(tensor && axis_expr, call->span_)
          << "tensor.dim requires a tensor and a constant axis";
      int64_t axis = axis_expr->value_;
      if (axis < 0) axis += static_cast<int64_t>(tensor->shape_.size());
      INTERNAL_CHECK_SPAN(axis >= 0 && static_cast<size_t>(axis) < tensor->shape_.size(), call->span_)
          << "tensor.dim axis is out of range";
      // The tensor operand is not a scalar ABI argument. Only symbols in the
      // selected declared extent must be recovered from runtime tensor shapes.
      CollectVarsFromShapeExprImpl(tensor->shape_[axis], seen, out);
      return;
    }
    for (const auto& arg : call->args_) {
      CollectVarsFromShapeExprImpl(arg, seen, out);
    }
    return;
  }
  if (auto tget = As<ir::TupleGetItemExpr>(expr)) {
    CollectVarsFromShapeExprImpl(tget->tuple_, seen, out);
    return;
  }
  if (As<ir::ConstInt>(expr) || As<ir::ConstFloat>(expr) || As<ir::ConstBool>(expr)) {
    return;
  }
  INTERNAL_UNREACHABLE_SPAN(expr->span_) << "CollectVarsFromShapeExpr: unsupported shape expression node";
}

// Collect tensor-shape dyn Vars across a function's tensor params.
// Used both to reserve %argN names upfront (so NewNamedTemp does not collide)
// and to emit the trailing index params on the MLIR func.func signature.
std::vector<VarPtr> CollectTensorShapeDynVarsImpl(const FunctionPtr& func) {
  std::vector<VarPtr> dyn_vars;
  std::set<const ir::Var*> seen;
  // An explicit scalar payload already binds this identity. Appending another
  // dimension argument would overwrite its MLIR binding and desynchronise the
  // kernel signature from the wrapper's dispatch payload.
  for (const auto& param : func->params_) {
    if (As<ScalarType>(param->GetType())) seen.insert(param.get());
  }
  for (const auto& param : func->params_) {
    if (auto tensor_type = ir::AsTensorTypeLike(param->GetType())) {
      for (const auto& dim : tensor_type->shape_) {
        CollectVarsFromShapeExprImpl(dim, seen, dyn_vars);
      }
    }
  }
  return dyn_vars;
}

// `array.update_element` is SSA-functional in the IR (returns a fresh
// ArrayType value), but on-core arrays lower to a single `pto.declare_local_array`
// that is mutated in place. Aliasing the result Var to the input array's SSA
// name lets the emitted `pto.local_array_set` write the same storage — no copy.
bool ShouldAliasArrayUpdateResultToInput(const AssignStmtPtr& stmt) {
  auto call = As<ir::Call>(stmt->value_);
  return call && ir::IsOp(call, "array.update_element") && !call->args_.empty() &&
         As<ir::ArrayType>(stmt->var_->GetType());
}

const auto& FlattenBody = transform_utils::FlattenToStmts;

// Indexes every `<var> = TupleGetItemExpr(tuple_var, i)` AssignStmt in a body,
// keyed by the tuple Var. One walk builds the whole index, so a multi-output
// emitter resolves its DPS destinations by lookup rather than by rescanning the
// body per call. IRVisitor auto-recurses through all statement kinds
// (Seq/For/If/While/Scope/Inline/...), so this stays correct regardless of where
// the tuple-returning call is nested.
class TupleConsumerCollector : public ir::IRVisitor {
 public:
  explicit TupleConsumerCollector(ir::ProgramPtr program) : program_(std::move(program)) {}
  [[nodiscard]] std::map<const ir::Var*, std::vector<ir::VarPtr>> Take() { return std::move(index_); }

 protected:
  void VisitStmt_(const ir::AssignStmtPtr& op) override {
    auto call = As<ir::Call>(op->value_);
    auto source = ir::AsVarLike(op->value_);
    if (ir::ResolveVFCall(call, program_) || (source && aliases_.count(source.get()))) {
      aliases_.insert(op->var_.get());
    }
    // PrepareTupleOutputs allocates Tile destinations. Tensor projections borrow GM storage.
    if (auto tge = As<ir::TupleGetItemExpr>(op->value_); tge && As<TileType>(op->var_->GetType())) {
      if (auto base = As<ir::Var>(tge->tuple_); base && tge->index_ >= 0) {
        // VF tuple elements are borrowed aliases, not hardware DPS destinations.
        if (aliases_.count(base.get())) return;
        auto& elements = index_[base.get()];
        const auto index = static_cast<size_t>(tge->index_);
        if (elements.size() <= index) elements.resize(index + 1, nullptr);
        // Only one Var can be the hardware destination for an element. A second
        // binding would silently win, and the first one's own allocation would
        // stay unwritten for its consumers to read as uninitialized data.
        INTERNAL_CHECK_SPAN(!elements[index], op->span_)
            << "Internal error: element " << index << " of tuple '" << base->name_hint_
            << "' is bound twice, by '" << elements[index]->name_hint_ << "' and '" << op->var_->name_hint_
            << "'; only one of them can name the destination the "
            << "instruction writes";
        elements[index] = op->var_;
      }
    }
    ir::IRVisitor::VisitStmt_(op);
  }

 private:
  std::map<const ir::Var*, std::vector<ir::VarPtr>> index_;
  ir::ProgramPtr program_;
  std::set<const ir::Var*> aliases_;
};

}  // namespace

std::vector<VarPtr> CollectVarsFromShapeExpr(const ExprPtr& expr) {
  std::vector<VarPtr> out;
  std::set<const ir::Var*> seen;
  CollectVarsFromShapeExprImpl(expr, seen, out);
  return out;
}

std::vector<VarPtr> CollectTensorShapeDynVars(const FunctionPtr& func) {
  return CollectTensorShapeDynVarsImpl(func);
}

// ========================================================================
// Constructors
// ========================================================================

PTOCodegen::PTOCodegen() : fs_(std::make_unique<FunctionState>()), backend_(backend::GetBackend()) {
  CHECK(backend_ != nullptr) << "PTOCodegen requires a configured backend";
}

PTOCodegen::PTOCodegen(const backend::Backend* backend)
    : fs_(std::make_unique<FunctionState>()), backend_(backend) {
  CHECK(backend != nullptr) << "Backend cannot be null";
}

PTOCodegen::~PTOCodegen() = default;

ir::scalar_offset_facts::ScalarOffsetFacts PTOCodegen::GetScalarOffsetFacts() {
  if (!scalar_offset_facts_) {
    scalar_offset_facts_ = std::make_shared<ir::scalar_offset_facts::ScalarOffsetFactStore>(
        scalar_offset_program_ ? scalar_offset_program_ : vf_program_);
  }
  return scalar_offset_facts_->Facts();
}

void PTOCodegen::SetScalarOffsetProgram(const ProgramPtr& program) {
  scalar_offset_program_ = program;
  scalar_offset_facts_.reset();
}

void PTOCodegen::WarnIfHighPrecisionIgnored(const std::string& op_name, const std::string& pto_op_name,
                                            const ir::Span& span) {
  const auto& toolchain = backend_->RequireExtension<backend::AscendTargetSpec>().toolchain;
  // The pinned A2/A3 ISA implements high-precision TREM as well as A5.
  if (toolchain.honors_high_precision_algorithm || pto_op_name == "pto.trem") return;
  if (!reported_precision_sites_.insert(op_name + "@" + span.to_string()).second) return;

  const auto& arch = toolchain.pto_target_arch;
  ir::EmitDiagnostics({Diagnostic(DiagnosticSeverity::Warning, "HighPrecisionIgnored", 0,
                                  op_name + "(high_precision=True) is not supported on the '" + arch +
                                      "' backend: PTO-ISA implements the high-precision algorithm only "
                                      "on a5, so " +
                                      pto_op_name +
                                      " runs the default algorithm and the result is bit-identical to "
                                      "high_precision=False.",
                                  span)},
                      "pto_codegen");
}

// ========================================================================
// Generate entry and GenerateFunction
// ========================================================================

std::string PTOCodegen::Generate(const ProgramPtr& program, bool emit_tile_addr, bool emit_source_loc) {
  bundle_output_ = false;
  separate_vf_ = false;
  return GenerateImpl(program, emit_tile_addr, emit_source_loc);
}

PTOCodegenBundle PTOCodegen::GenerateBundle(const ProgramPtr& program, bool emit_tile_addr,
                                            bool emit_source_loc, bool diagnostic_only) {
  bundle_output_ = true;
  separate_vf_ = !diagnostic_only;
  auto caller = GenerateImpl(program, emit_tile_addr, emit_source_loc);
  return {std::move(caller), vf_helpers_, entry_helpers_};
}

void PTOCodegen::RecordEntryHelperUse(const std::string& symbol) {
  INTERNAL_CHECK(fs_->core.current_function) << "Internal error: helper use requires a current entry";
  const auto& function = fs_->core.current_function;
  const auto entry = entry_helpers_.find(function->name_);
  INTERNAL_CHECK_SPAN(entry != entry_helpers_.end(), function->span_)
      << "Internal error: helper use requires an emitted InCore entry: " << function->name_;
  if (entry_helper_uses_.emplace(function->name_, symbol).second) {
    entry->second.push_back(symbol);
  }
}

std::string PTOCodegen::RegisterScalarAccess(const std::string& bits, bool load) {
  CHECK(bundle_output_) << "Mixed scalar device accesses require generate_bundle for separate PTO modules";
  const bool cube = IsAICFunction();
  const std::string core = cube ? "aic" : "aiv";
  const std::string name = std::string("__pypto_") + (load ? "ld_dev_" : "st_dev_") + bits + "_" + core;
  const auto symbol = name + "_mix_" + core;
  RecordEntryHelperUse(name);
  if (scalar_access_declarations_.count(symbol)) return symbol;

  const auto ptr = "!pto.ptr<" + bits + ">";
  const auto result = load ? " -> " + bits : "";
  scalar_access_declarations_.emplace(symbol,
                                      "(" + ptr + ", index" + (load ? "" : ", " + bits) + ")" + result);
  VFHelper helper;
  helper.kind = "scalar";
  helper.symbol = name;
  helper.adapter_symbol = symbol;
  std::ostringstream source;
  source
      << R"(module attributes {pto.target_arch = "a5", pto.backend = "vpto", pto.kernel_kind = #pto.kernel_kind<)"
      << (cube ? "cube" : "vector") << ">} {\n  func.func @" << name << "(%p: " << ptr << ", %i: index"
      << (load ? "" : ", %v: " + bits) << ")" << result << " attributes {pto.aicore} {\n    ";
  if (load) {
    source << "%v = pto.ld_dev %p[%i] : " << ptr << ", index -> " << bits << "\n    return %v : " << bits;
  } else {
    source << "pto.st_dev %v, %p[%i] : " << ptr << ", index, " << bits << "\n    return";
  }
  source << "\n  }\n}\n";
  helper.source = source.str();
  vf_helpers_.push_back(std::move(helper));
  return symbol;
}

std::string PTOCodegen::GenerateImpl(const ProgramPtr& program, bool emit_tile_addr, bool emit_source_loc) {
  ir::return_lineage::ScopedTraceCache lineage_cache;
  vf_helpers_.clear();
  scalar_access_declarations_.clear();
  c2v_release_symbols_.clear();
  vf_program_ = program;
  // A separately emitted unit shares Function/Var identities with its full
  // program. Discard a configured context if the generator receives another unit.
  if (scalar_offset_program_) {
    for (const auto& [_, function] : program->functions_) {
      if (scalar_offset_program_->GetFunction(function->name_).get() != function.get()) {
        SetScalarOffsetProgram(nullptr);
        break;
      }
    }
  }
  if (!scalar_offset_program_) scalar_offset_facts_.reset();
  bound_vf_regions_.clear();
  entry_helpers_.clear();
  entry_helper_uses_.clear();
  simt_functions_.clear();
  simt_effects_.clear();
  simt_artifacts_.clear();
  used_simt_functions_.clear();
  reg_addresses_.clear();
  reg_tuple_values_.clear();
  inside_reg_scope_ = false;
  micro_reg_scope_ = false;
  squeeze_destination_.reset();
  squeeze_cursor_.clear();
  squeeze_pointer_type_.clear();
  size_t incore_count = 0, aic_count = 0, aiv_count = 0;
  for (const auto& [_, function] : program->functions_) {
    incore_count += ir::IsInCoreType(function->func_type_);
    aic_count += function->func_type_ == ir::FunctionType::AIC;
    aiv_count += function->func_type_ == ir::FunctionType::AIV;
  }
  // A mixed Group has one AIC function and one AIV function, even when both
  // vector lanes execute the AIV. Broader multi-entry VF execution is unqualified.
  supported_vf_entries_ = incore_count == 1 || (incore_count == 2 && aic_count == 1 && aiv_count == 1);
  VerifyVFInfrastructureCodegenPreconditions(program);
  emit_tile_addr_ = emit_tile_addr;
  emit_source_loc_ = emit_source_loc;
  current_span_ = nullptr;
  stream_.str("");
  stream_.clear();
  fs_->core.constants_section.str("");
  fs_->core.constants_section.clear();
  fs_->core.body_section.str("");
  fs_->core.body_section.clear();
  gm_slot_buffer_offsets_.clear();
  needs_deferred_completion_adapter_ = false;
  urma_adapter_signatures_.clear();
  reported_precision_sites_.clear();
  for (const auto& [_, function] : program->functions_) {
    if (function->func_type_ == ir::FunctionType::SIMT) simt_functions_.emplace(function->name_, function);
  }
  PrepareGMSlotBufferLayout(program);

  const std::string target_arch =
      backend_->RequireExtension<backend::AscendTargetSpec>().toolchain.pto_target_arch;
  // Select the compiler from structured IR, before serializing it. EmitC cannot
  // legalize vecscope or the native sort operations.
  class NativeHelperDetector : public ir::IRVisitor {
   public:
    bool found = false;
    bool manual_sync = false;
    std::set<const ir::Function*> native_sort_entries;

    void VisitFunction(const ir::FunctionPtr& function) override {
      native_sort_ = false;
      IRVisitor::VisitFunction(function);
      if (native_sort_) native_sort_entries.insert(function.get());
    }

   protected:
    void VisitStmt_(const ir::RegScopeStmtPtr& scope) override {
      found = true;
      manual_sync |= !scope->AutoSync();
    }
    void VisitStmt_(const ir::SimtLaunchStmtPtr&) override { found = true; }
    void VisitExpr_(const ir::CallPtr& call) override {
      native_sort_ |= ir::IsOp(call, "tile.vbitsort") || ir::IsOp(call, "tile.vmrgsort4");
      IRVisitor::VisitExpr_(call);
    }

   private:
    bool native_sort_ = false;
  } detector;
  detector.VisitProgram(program);
  // A manual RegScope carries its own PTOAS synchronization option, so even
  // a diagnostic bundle needs the individual helper modules in this case.
  separate_vf_ |= bundle_output_ && detector.manual_sync;
  stream_ << "module attributes {pto.target_arch = \"" << target_arch << "\"";
  if ((detector.found && !separate_vf_) || !detector.native_sort_entries.empty()) {
    stream_ << ", pto.backend = \"vpto\"";
  }
  stream_ << "} {\n";

  for (const auto& [gvar, func] : program->functions_) {
    if (func->func_type_ == ir::FunctionType::SIMT || func->func_type_ == ir::FunctionType::VF) continue;
    INTERNAL_CHECK_SPAN(ir::IsInCoreType(func->func_type_), func->span_)
        << "PTO backend only supports InCore-variant functions (InCore, AIC, AIV), but function '"
        << func->name_ << "' has type " << ir::FunctionTypeToString(func->func_type_);
    // Keep empty entries as well, so consumers can distinguish an emitted
    // function with no helper dependencies from a missing ownership record.
    entry_helpers_.try_emplace(func->name_);
    GenerateFunction(func, detector.native_sort_entries.count(func.get()) != 0);
  }
  if (!separate_vf_) {
    for (const auto& name : used_simt_functions_) stream_ << GenerateSimtFunction(simt_functions_.at(name));
  }

  if (needs_deferred_completion_adapter_) {
    for (const auto& [gvar, func] : program->functions_) {
      CHECK_SPAN(func->name_ != kDeferredCompletionAdapterName, func->span_)
          << "Function name '" << kDeferredCompletionAdapterName
          << "' is reserved for PyPTO's deferred-completion runtime adapter";
    }
  }

  for (const auto& entry : urma_adapter_signatures_) {
    for (const auto& [gvar, func] : program->functions_) {
      CHECK_SPAN(func->name_ != entry.first, func->span_)
          << "Function name '" << entry.first << "' is reserved for PyPTO's URMA async transfer adapter";
    }
  }

  for (const auto& [type, symbol] : c2v_release_symbols_) {
    for (const auto& [gvar, func] : program->functions_) {
      CHECK_SPAN(func->name_ != symbol, func->span_) << "Reserved C2V release symbol: " << symbol;
    }
    stream_ << "  func.func private @" << symbol << "(%tile: " << type << ") attributes "
            << "{pto.ptodsl.subkernel_helper = \"simd\", pto.tileop.effects = [\"readwrite\"]} {\n"
               "    return\n  }\n";
  }
  EmitDeferredCompletionAdapterDeclaration();
  EmitUrmaTransferAdapterDeclarations();
  for (const auto& [symbol, signature] : scalar_access_declarations_) {
    stream_ << "  func.func private @" << symbol << signature << "\n";
  }
  for (const auto& helper : vf_helpers_) {
    for (const auto& [gvar, func] : program->functions_) {
      CHECK_SPAN(func->name_ != helper.symbol && func->name_ != helper.adapter_symbol, func->span_)
          << "Reserved VF helper/adapter symbol: " << func->name_;
    }
    if (helper.kind != "scalar") EmitVFAdapter(helper);
  }

  stream_ << "}\n";
  return stream_.str();
}

void PTOCodegen::PrepareGMSlotBufferLayout(const ProgramPtr& program) {
  std::map<std::pair<int, int>, int> slot_size_by_pipe;
  std::map<std::pair<int, int>, int> slot_count_by_pipe;

  std::function<void(const std::vector<StmtPtr>&)> scan_stmts;
  scan_stmts = [&](const std::vector<StmtPtr>& stmts) {
    for (const auto& stmt : stmts) {
      auto call = transform_utils::GetCallFromStmt(stmt);
      if (ir::op_predicates::IsInitializePipe(call)) {
        const int pipe_id = call->GetKwarg<int>("id", 0);
        const int dir_mask = call->GetKwarg<int>("dir_mask", 0);
        const int slot_size = call->GetKwarg<int>("slot_size", 0);
        const int slot_num = call->GetKwarg<int>("slot_num", 0);
        if (dir_mask > 0 && slot_size > 0) {
          const auto key = std::make_pair(pipe_id, dir_mask);
          const int slot_count = gm_pipe::EffectiveSlotCount(dir_mask, slot_num);
          auto [nit, ninserted] = slot_count_by_pipe.emplace(key, slot_count);
          CHECK(ninserted || nit->second == slot_count)
              << "initialize_pipe for frontend pipe id " << pipe_id << " and dir_mask " << dir_mask
              << " uses inconsistent slot counts: " << nit->second << " and " << slot_count;
          auto [it, inserted] = slot_size_by_pipe.emplace(key, slot_size);
          CHECK(inserted || it->second == slot_size)
              << "initialize_pipe for frontend pipe id " << pipe_id << " and dir_mask " << dir_mask
              << " uses inconsistent slot_size values: " << it->second << " and " << slot_size;
        }
      }
      if (auto for_stmt = As<ir::ForStmt>(stmt)) {
        scan_stmts(for_stmt->body_->stmts_->stmts_);
      } else if (auto if_stmt = As<ir::IfStmt>(stmt)) {
        scan_stmts(if_stmt->then_body_->stmts_->stmts_);
        if (if_stmt->HasElse()) {
          scan_stmts(if_stmt->else_body_->stmts_->stmts_);
        }
      } else if (auto while_stmt = As<ir::WhileStmt>(stmt)) {
        scan_stmts(while_stmt->body_->stmts_->stmts_);
      }
    }
  };

  for (const auto& [gvar, func] : program->functions_) {
    (void)gvar;
    if (func->body_) {
      scan_stmts(FlattenBody(func->body_));
    }
  }

  // Each pipe's region must advance by its FULL footprint — both rings of a bidirectional pipe,
  // and an explicit slot_num where given — or the next pipe's base lands inside this one. This
  // has to stay in step with ComputeGMPipeWorkspaceElements, which sizes the whole workspace;
  // both derive it from gm_pipe_layout.h.
  int64_t byte_offset = 0;
  for (const auto& [key, slot_size] : slot_size_by_pipe) {
    gm_slot_buffer_offsets_[key] = byte_offset;
    const int dir_mask = key.second;
    CHECK(gm_pipe::SlotCountForDirMask(dir_mask) > 0)
        << "initialize_pipe has invalid dir_mask for GM slot buffer: " << dir_mask;
    auto num_it = slot_count_by_pipe.find(key);
    const int slot_count = num_it != slot_count_by_pipe.end() ? num_it->second : 0;
    const int64_t pipe_bytes = gm_pipe::FootprintBytes(dir_mask, slot_count, slot_size);
    CHECK(byte_offset <= std::numeric_limits<int64_t>::max() - pipe_bytes)
        << "GM slot buffer offset overflow while assigning frontend pipe id " << key.first;
    byte_offset += pipe_bytes;
  }
}

// ========================================================================
// Distributed N6: inline peer-offset (CommContext) arithmetic
// ========================================================================

std::string PTOCodegen::EmitCommRemoteOffsetInline(const std::string& ctx_ssa, const std::string& peer_ssa,
                                                   const DataType& dtype) {
  // Sub-byte dtypes (bool / 4-bit) have no whole-byte element stride, so the
  // byte→element division at the bottom is ill-defined. Fail here, at the op
  // call site, where the CHECK message still has caller context.
  const size_t elem_bits = dtype.GetBit();
  CHECK(elem_bits >= 8 && elem_bits % 8 == 0)
      << "Distributed remote ops only support byte-sized element types, got " << dtype.ToString() << " ("
      << elem_bits << " bits)";
  const int64_t elem_size_bytes = static_cast<int64_t>(elem_bits / 8);

  namespace cl = codegen::distributed::comm_layout;
  // CommContext field indices, expressed in u64 slots (one ``pto.load``
  // step = one slot). Pinned via static_assert in
  // include/pypto/codegen/distributed/comm_layout.h so a runtime ABI shift
  // fails PyPTO compilation rather than silently emitting wrong addresses.
  const int64_t k_rank_idx = static_cast<int64_t>(cl::kRankIdOffset / cl::kWindowSlotStride);
  const int64_t k_win_idx = static_cast<int64_t>(cl::kWindowsInOffset / cl::kWindowSlotStride);

  // Every value below gets a fresh SSA name (constants are deduplicated into
  // the function's constants section), so a function may hold any number of
  // remote ops without name collisions.
  const std::string c_r = GetOrEmitConstant(k_rank_idx, DataType::INDEX);
  const std::string c_w = GetOrEmitConstant(k_win_idx, DataType::INDEX);

  // Read rankId (the low 32 bits of the (rankId, rankNum) 8-byte slot at
  // u64 index k_rank_idx).
  const std::string rk_pair = NewTemp();
  Emit(rk_pair + " = pto.load " + ctx_ssa + "[" + c_r + "] : !pto.ptr<i64>, index -> i64");
  const std::string rk_i32 = NewTemp();
  Emit(rk_i32 + " = arith.trunci " + rk_pair + " : i64 to i32");
  const std::string rk_idx = NewTemp();
  Emit(rk_idx + " = arith.index_cast " + rk_i32 + " : i32 to index");

  // local_base = windowsIn[rankId]
  const std::string lb_off = NewTemp();
  Emit(lb_off + " = arith.addi " + c_w + ", " + rk_idx + " : index");
  const std::string lbase = NewTemp();
  Emit(lbase + " = pto.load " + ctx_ssa + "[" + lb_off + "] : !pto.ptr<i64>, index -> i64");

  // peer_base = windowsIn[peer]
  const std::string pb_off = NewTemp();
  Emit(pb_off + " = arith.addi " + c_w + ", " + peer_ssa + " : index");
  const std::string pbase = NewTemp();
  Emit(pbase + " = pto.load " + ctx_ssa + "[" + pb_off + "] : !pto.ptr<i64>, index -> i64");

  // delta_bytes = peer_base - local_base; converted to an element offset
  // because pto.addptr takes element counts, not bytes.
  const std::string dbytes = NewTemp();
  Emit(dbytes + " = arith.subi " + pbase + ", " + lbase + " : i64");
  const std::string esize = GetOrEmitConstant(elem_size_bytes, DataType::INT64);
  const std::string delems_i = NewTemp();
  Emit(delems_i + " = arith.divsi " + dbytes + ", " + esize + " : i64");
  const std::string delems = NewTemp();
  Emit(delems + " = arith.index_cast " + delems_i + " : i64 to index");
  return delems;
}

std::string PTOCodegen::RegisterDeferredCompletionAdapter() {
  needs_deferred_completion_adapter_ = true;
  return kDeferredCompletionAdapterName;
}

void PTOCodegen::EmitDeferredCompletionAdapterDeclaration() {
  if (!needs_deferred_completion_adapter_) return;
  stream_ << "  func.func private @" << kDeferredCompletionAdapterName
          << "(!pto.ptr<i64>, !pto.ptr<i32>, i64, i64)\n";
}

std::string PTOCodegen::RegisterUrmaTransferAdapter(bool is_put, DataType dtype) {
  const std::string element = DataTypeToMLIR(dtype);
  CHECK(element.rfind("!pto.", 0) != 0 && element != "index" && element != "i1")
      << "URMA async transfer does not support element type '" << element << "'";
  const std::string symbol = std::string("pypto_urma_") + (is_put ? "put" : "get") + "_async_" + element;
  const std::string ptr = "!pto.ptr<" + element + ">";
  RegisterUrmaAdapter(
      symbol, "(!pto.ptr<i64>, !pto.ptr<i64>, " + ptr + ", " + ptr + ", i64, i64, i64, i64, i64, i64)");
  return symbol;
}

void PTOCodegen::RegisterUrmaAdapter(const std::string& symbol, const std::string& signature) {
  urma_adapter_signatures_[symbol] = signature;
}

void PTOCodegen::EmitUrmaTransferAdapterDeclarations() {
  for (const auto& entry : urma_adapter_signatures_) {
    stream_ << "  func.func private @" << entry.first << entry.second << "\n";
  }
}

void PTOCodegen::GenerateFunction(const FunctionPtr& func, bool native_sort_entry) {
  if (!simt_functions_.empty() || func->func_type_ == ir::FunctionType::AIC) {
    TileProvenanceChecker().Check(func->body_);
  }
  if (UsesBufferIR(func)) {
    GenerateBufferFunction(func);
    return;
  }
  fs_->Reset();
  fs_->core.current_function = func;
  fs_->core.truncating_floor_div_mod = PrepareScalarFloorDivMod(func->body_, func->params_);

  // Collect storage potentially affected by set_validshape before emission.
  // Loop backedges and phi aliases cannot be resolved from the current
  // emission prefix alone. Over-approximating aliases by base is safe.
  {
    class CubeValidityUpdates : public ir::IRVisitor {
     public:
      std::set<const ir::Var*> bases;
      bool has_unbound = false;

     protected:
      void VisitExpr_(const ir::CallPtr& call) override {
        if (ir::IsOp(call, "tile.set_validshape")) {
          const auto tile = As<ir::TileType>(call->args_[0]->GetType());
          const auto ref = tile ? tile->memref_.value_or(nullptr) : nullptr;
          if (ref && ref->base_) {
            bases.insert(ref->base_.get());
          } else {
            has_unbound = true;
          }
        }
        ir::IRVisitor::VisitExpr_(call);
      }
    } updates;
    updates.VisitStmt(func->body_);
    fs_->shape.cube_validity_mutated_bases = std::move(updates.bases);
    fs_->shape.has_unbound_validity_update = updates.has_unbound;
  }

  std::map<const ir::Var*, ir::VarPtr> mx_scale_payloads;
  // Resolve MX consumer pairs before emitting the scale writes.
  {
    class MxScaleBindingCollector : public ir::IRVisitor {
     public:
      std::map<const ir::Var*, ir::VarPtr> bindings;
      std::set<const ir::Var*> extracts;
      std::map<const ir::Var*, size_t> uses;
      std::map<const ir::Var*, size_t> binding_uses;
      std::vector<std::pair<ir::VarPtr, ir::VarPtr>> all_bindings;
      std::map<const ir::Var*, ir::VarPtr> scale_aliases;
      std::map<const ir::Var*, ir::VarPtr> loop_storage;
      std::set<const ir::Var*> data_subviews;
      // The allocation analyzer tracks the concrete producers, not phi or
      // loop-carried SSA handles. Keep their incoming value graph separately.
      std::map<const ir::Var*, std::vector<ir::VarPtr>> incoming_values;
      std::map<const ir::Var*, size_t> definitions;
      std::unordered_map<const ir::Var*, ExprPtr> index_defs;
      size_t next_definition = 1;

     protected:
      void VisitStmt_(const ir::AssignStmtPtr& stmt) override {
        if (auto type = As<ScalarType>(stmt->var_->GetType());
            type && (type->dtype_.IsInt() || type->dtype_ == DataType::INDEX) &&
            !transform_utils::ExprContainsCallLike(stmt->value_)) {
          index_defs.emplace(stmt->var_.get(), stmt->value_);
        }
        auto call = As<ir::Call>(stmt->value_);
        auto tile = As<ir::TileType>(stmt->var_->GetType());
        if (tile && (tile->GetMemorySpace() == ir::MemorySpace::LeftScale ||
                     tile->GetMemorySpace() == ir::MemorySpace::RightScale)) {
          if (ir::IsOp(call, "tile.extract")) extracts.insert(stmt->var_.get());
          // Follow the registry's storage alias contract, including metadata
          // updates and descriptor views. A late alias is not a new scale write.
          if (auto scale = ir::AsVarLike(ir::op_predicates::GetBufferAliasSource(stmt->value_))) {
            scale_aliases.emplace(stmt->var_.get(), scale);
          }
          if (ir::IsOp(call, "tile.bind_scale_addr")) {
            if (auto data = ir::AsVarLike(call->args_[0])) {
              all_bindings.emplace_back(stmt->var_, data);
            }
          }
        } else if (tile && (tile->GetMemorySpace() == ir::MemorySpace::Left ||
                            tile->GetMemorySpace() == ir::MemorySpace::Right)) {
          if (ir::IsOp(call, "tile.slice")) data_subviews.insert(stmt->var_.get());
          if (auto source = ir::op_predicates::GetBufferAliasSource(stmt->value_)) {
            RecordIncoming(stmt->var_, source);
          }
        }
        // Count only RHS uses; assignment targets are definitions.
        VisitExpr(stmt->value_);
        definitions[stmt->var_.get()] = next_definition++;
      }
      void RecordIncoming(const ir::VarPtr& target, const ir::ExprPtr& value) {
        if (!As<ir::TileType>(target->GetType())) return;
        // Preserve an unknown incoming edge rather than silently ignoring it.
        incoming_values[target.get()].push_back(ir::AsVarLike(value));
      }
      void RecordYields(const std::vector<ir::VarPtr>& targets, const ir::ControlFlowBodyPtr& body) {
        for (size_t i = 0; i < targets.size(); ++i) {
          RecordIncoming(targets[i], body->yield_values_[i]);
        }
      }
      void RecordLoopSources(const std::vector<ir::IterArgPtr>& args, const std::vector<ir::VarPtr>& returns,
                             const ir::ControlFlowBodyPtr& body) {
        for (size_t i = 0; i < args.size(); ++i) {
          RecordIncoming(args[i], args[i]->initValue_);
          RecordIncoming(args[i], body->yield_values_[i]);
          if (i < returns.size()) RecordIncoming(returns[i], args[i]);
          if (auto init = ir::AsVarLike(args[i]->initValue_)) {
            loop_storage.emplace(args[i].get(), init);
            if (i < returns.size()) loop_storage.emplace(returns[i].get(), init);
          }
        }
      }
      void VisitStmt_(const ir::IfStmtPtr& stmt) override {
        ir::IRVisitor::VisitStmt_(stmt);
        RecordYields(stmt->return_vars_, stmt->then_body_);
        RecordYields(stmt->return_vars_, stmt->else_body_);
        for (const auto& var : stmt->return_vars_) definitions[var.get()] = next_definition++;
      }
      void VisitStmt_(const ir::ForStmtPtr& stmt) override {
        for (const auto& arg : stmt->iter_args_) definitions[arg.get()] = next_definition++;
        ir::IRVisitor::VisitStmt_(stmt);
        RecordLoopSources(stmt->iter_args_, stmt->return_vars_, stmt->body_);
        for (const auto& var : stmt->return_vars_) definitions[var.get()] = next_definition++;
      }
      void VisitStmt_(const ir::WhileStmtPtr& stmt) override {
        for (const auto& arg : stmt->iter_args_) definitions[arg.get()] = next_definition++;
        ir::IRVisitor::VisitStmt_(stmt);
        RecordLoopSources(stmt->iter_args_, stmt->return_vars_, stmt->body_);
        for (const auto& var : stmt->return_vars_) definitions[var.get()] = next_definition++;
      }
      void VisitExpr_(const ir::VarPtr& var) override { ++uses[var.get()]; }
      void VisitExpr_(const ir::CallPtr& call) override {
        if (ir::IsOp(call, "tile.tget_scale_addr")) {
          auto scale = ir::AsVarLike(call->args_[0]);
          auto data = ir::AsVarLike(call->args_[1]);
          if (scale && data) {
            ++binding_uses[scale.get()];
            all_bindings.emplace_back(scale, data);
            auto [it, inserted] = bindings.emplace(scale.get(), data);
            if (!inserted && it->second != data) it->second.reset();
          }
        }
        ir::IRVisitor::VisitExpr_(call);
      }
    };
    MxScaleBindingCollector collector;
    for (const auto& param : func->params_) collector.definitions[param.get()] = 0;
    collector.VisitStmt(func->body_);
    // Direct extraction is supported only for its paired MX operands. Check
    // every extracted scale, including one whose only binding is hidden behind
    // an alias or a control-flow result, before filtering the binding map.
    for (const auto* scale : collector.extracts) {
      CHECK_SPAN(collector.uses[scale] == collector.binding_uses[scale], scale->span_)
          << "MX scale TEXTRACT output must only be used by its paired MX matmul";
    }
    // Only the producer's own destination can be rebound before TEXTRACT.
    for (auto it = collector.bindings.begin(); it != collector.bindings.end();) {
      if (!collector.extracts.count(it->first)) {
        it = collector.bindings.erase(it);
      } else {
        CHECK_SPAN(it->second, it->first->span_)
            << "MX scale TEXTRACT requires a single corresponding data tile";
        const auto def = collector.definitions.find(it->second.get());
        // The scale's live range must be contained in that of its data tile.
        // A scale-first producer could otherwise overlap another scale while
        // the allocator reuses the two non-overlapping L0 data addresses.
        CHECK_SPAN(def != collector.definitions.end() && def->second < collector.definitions.at(it->first),
                   it->first->span_)
            << "Define the MX data tile before extracting its corresponding scale tile";
        ++it;
      }
    }
    // Boxed Left/Right slice MemRefs use logical row-major byte offsets,
    // not the hardware fractal addresses. Follow storage/view and control-flow
    // aliases to the original allocations. Use their whole backing ranges for
    // interference checks: disjoint logical windows need not be disjoint in L0.
    struct DataFootprint {
      bool has_subview = false;
      bool unknown = false;
      std::vector<ir::MemRefPtr> refs;
    };
    std::map<const ir::Var*, DataFootprint> footprints;
    fs_->tile.mx_scale_subview_data = collector.data_subviews;
    if (!collector.all_bindings.empty()) {
      for (const auto& [scale, data] : collector.all_bindings) {
        auto [it, inserted] = footprints.try_emplace(data.get());
        if (!inserted) continue;
        auto& footprint = it->second;
        std::vector<const ir::Var*> pending{data.get()};
        std::set<const ir::Var*> visited;
        while (!pending.empty()) {
          const auto* var = pending.back();
          pending.pop_back();
          if (!visited.insert(var).second) continue;
          footprint.has_subview |= collector.data_subviews.count(var) != 0;
          auto incoming = collector.incoming_values.find(var);
          if (incoming != collector.incoming_values.end()) {
            for (const auto& source : incoming->second) {
              if (source) {
                pending.push_back(source.get());
              } else {
                footprint.unknown = true;
              }
            }
          } else if (auto type = ir::GetTileTypeWithMemRef(var->GetType())) {
            footprint.refs.push_back(ir::GetDefinedMemRef(type));
          } else {
            footprint.unknown = true;
          }
        }
        if (footprint.has_subview) {
          fs_->tile.mx_scale_subview_data.insert(data.get());
          footprint.unknown |= footprint.refs.empty();
        } else {
          // Preserve the existing precise MemRef comparison for ordinary data
          // descriptors, rather than inflating all aliases to their roots.
          footprint.refs.clear();
          if (auto type = ir::GetTileTypeWithMemRef(data->GetType())) {
            footprint.refs.push_back(ir::GetDefinedMemRef(type));
          }
        }
      }
    }
    if (collector.all_bindings.size() > 1) {
      const auto liveness = ir::AnalyzeAllocationLifetimes(func).var_liveness;
      auto root = [&](const ir::Var* scale) {
        auto it = collector.scale_aliases.find(scale);
        while (it != collector.scale_aliases.end()) {
          scale = it->second.get();
          it = collector.scale_aliases.find(scale);
        }
        return scale;
      };
      // Extend the producer's individual live range through both DPS aliases
      // and later tget_scale_addr results, without conflating reused MemRefs.
      std::map<const ir::Var*, int> last_uses;
      for (const auto& [var, interval] : liveness) {
        const auto* producer = root(var);
        auto [it, inserted] = last_uses.emplace(producer, interval.second);
        if (!inserted) it->second = std::max(it->second, interval.second);
      }
      // Follow untracked phi/loop handles to their possible concrete producers,
      // including the init and backedge of loop carries. Union the intervals and
      // binding-result uses; a cycle or an unknown terminal must never make the
      // check optimistic. If no tracked origin is available, conservatively
      // treat the value as live for the whole function.
      auto scale_lifetime = [&](const ir::Var* producer) {
        const auto unknown = std::make_pair(0, std::numeric_limits<int>::max());
        int first = std::numeric_limits<int>::max();
        int last = 0;
        std::vector<const ir::Var*> pending{producer};
        std::set<const ir::Var*> visited;
        while (!pending.empty()) {
          const auto* var = root(pending.back());
          pending.pop_back();
          if (!visited.insert(var).second) continue;
          if (auto use = last_uses.find(var); use != last_uses.end()) {
            last = std::max(last, use->second);
          }
          if (auto interval = liveness.find(var); interval != liveness.end()) {
            first = std::min(first, interval->second.first);
            last = std::max(last, interval->second.second);
          } else {
            auto incoming = collector.incoming_values.find(var);
            if (incoming == collector.incoming_values.end() || incoming->second.empty()) return unknown;
            for (const auto& source : incoming->second) {
              if (!source) return unknown;
              pending.push_back(source.get());
            }
          }
        }
        return first == std::numeric_limits<int>::max() ? unknown : std::make_pair(first, last);
      };
      struct ScaleLifetime {
        const ir::Var* storage;
        ir::VarPtr data;
        int first;
        int last;
      };
      std::vector<ScaleLifetime> scales;
      std::set<std::pair<const ir::Var*, const ir::Var*>> seen;
      for (const auto& [scale, data] : collector.all_bindings) {
        const auto* producer = root(scale.get());
        if (!seen.emplace(producer, data.get()).second) continue;
        const auto [first, last] = scale_lifetime(producer);
        const auto* storage = producer;
        for (auto it = collector.loop_storage.find(storage); it != collector.loop_storage.end();
             it = collector.loop_storage.find(storage)) {
          storage = root(it->second.get());
        }
        scales.push_back({storage, data, first, last});
      }
      // Sweep in definition order, comparing only simultaneously live scales.
      std::sort(scales.begin(), scales.end(),
                [](const ScaleLifetime& a, const ScaleLifetime& b) { return a.first < b.first; });
      for (size_t i = 0; i < scales.size(); ++i) {
        const auto& a = scales[i];
        auto a_type = As<ir::TileType>(a.data->GetType());
        for (size_t j = i + 1; j < scales.size(); ++j) {
          const auto& b = scales[j];
          if (a.last < b.first) break;
          if (a.storage == b.storage) continue;
          auto b_type = As<ir::TileType>(b.data->GetType());
          if (a_type && b_type && a_type->GetMemorySpace() != b_type->GetMemorySpace()) continue;
          bool overlaps = a.data == b.data;
          const auto& a_footprint = footprints.at(a.data.get());
          const auto& b_footprint = footprints.at(b.data.get());
          if ((a_footprint.has_subview && a_footprint.unknown) ||
              (b_footprint.has_subview && b_footprint.unknown)) {
            overlaps = true;
          }
          for (const auto& a_ref : a_footprint.refs) {
            for (const auto& b_ref : b_footprint.refs) {
              auto a_off = As<ir::ConstInt>(a_ref->byte_offset_);
              auto b_off = As<ir::ConstInt>(b_ref->byte_offset_);
              if (a_off && b_off) {
                overlaps |= a_off->value_ <= b_off->value_
                                ? static_cast<uint64_t>(b_off->value_ - a_off->value_) < a_ref->size_
                                : static_cast<uint64_t>(a_off->value_ - b_off->value_) < b_ref->size_;
              } else if (a_ref->base_ == b_ref->base_) {
                overlaps |= !DisjointRotatingSlots(a_ref, b_ref, collector.index_defs);
              }
            }
          }
          CHECK_SPAN(!overlaps, b.storage->span_)
              << "Overlapping MX scale extractions cannot share a data allocation; "
                 "consume the first scale before extracting the next one";
        }
      }
    }
    if (!collector.all_bindings.empty()) {
      CHECK_SPAN(emit_tile_addr_, func->span_) << "MX Cube scale addresses require PyPTO memory planning";
      // A physical subview has its own address and terminates the alias walk.
      std::map<const ir::Var*, ir::VarPtr> origins;
      auto payload_origin = [&](const ir::VarPtr& data) {
        if (auto it = origins.find(data.get()); it != origins.end()) {
          return it->second;
        }
        std::vector<ir::VarPtr> pending{data};
        std::set<const ir::Var*> visited;
        ir::VarPtr origin;
        while (!pending.empty()) {
          auto var = pending.back();
          pending.pop_back();
          if (!var) return data;
          if (!visited.insert(var.get()).second) continue;
          auto incoming = collector.incoming_values.find(var.get());
          if (!collector.data_subviews.count(var.get()) && incoming != collector.incoming_values.end()) {
            pending.insert(pending.end(), incoming->second.begin(), incoming->second.end());
          } else {
            if (origin && origin != var) return data;
            origin = var;
          }
        }
        return origins.emplace(data.get(), origin ? origin : data).first->second;
      };
      for (const auto& [scale, data] : collector.all_bindings) {
        const auto payload = payload_origin(data);
        std::vector<ir::VarPtr> pending{scale};
        std::set<const ir::Var*> visited;
        while (!pending.empty()) {
          auto var = pending.back();
          pending.pop_back();
          if (!var || !visited.insert(var.get()).second) continue;
          auto [it, inserted] = mx_scale_payloads.emplace(var.get(), payload);
          if (!inserted && it->second != payload) {
            auto left = ir::GetTileTypeWithMemRef(it->second->GetType());
            auto right = ir::GetTileTypeWithMemRef(payload->GetType());
            CHECK_SPAN(left && right && !collector.data_subviews.count(it->second.get()) &&
                           !collector.data_subviews.count(payload.get()) &&
                           ir::CompareBaseAddress(ir::GetDefinedMemRef(left), ir::GetDefinedMemRef(right)) ==
                               ir::AddressRelation::kSame,
                       var->span_)
                << "MX scale allocation must correspond to a single payload address";
          }
          if (auto alias = collector.scale_aliases.find(var.get()); alias != collector.scale_aliases.end()) {
            pending.push_back(alias->second);
          } else if (auto incoming = collector.incoming_values.find(var.get());
                     incoming != collector.incoming_values.end()) {
            pending.insert(pending.end(), incoming->second.begin(), incoming->second.end());
          }
        }
      }
    }
  }

  // Index every `<var> = <tuple>[i]` binding once. A multi-output op's Call does
  // not carry its DPS destinations in args_ — the parser desugars them into
  // separate AssignStmts — so an emitter has to look them up. Resolving each
  // call by rescanning the body would be O(body) per call.
  {
    TupleConsumerCollector collector(vf_program_);
    collector.VisitStmt(func->body_);
    fs_->tile.tuple_element_index = collector.Take();
  }

  // Collect dyn-dim Vars from tensor-parameter shapes once. The same list
  // drives both name reservation (Site A below) and the trailing %argN: index
  // params on the MLIR signature (Site B further down) -- a single source of
  // truth keeps the two in lockstep.
  const std::vector<VarPtr> dyn_vars = CollectTensorShapeDynVars(func);

  // Attribute every symbol that appears in a parameter's valid_shape but NOT in
  // any physical shape to the parameter that declares it. Such a symbol gets no
  // trailing %argN slot (CollectTensorShapeDynVars walks shape_ only) and is
  // bound at the call site, so the kernel cannot materialize it. Recording the
  // origin here lets GetVarName name the parameter if the symbol ever reaches
  // an emitted expression.
  {
    std::set<const ir::Var*> shape_bound;
    for (const auto& dyn_var : dyn_vars) shape_bound.insert(dyn_var.get());
    for (const auto& param : func->params_) {
      auto tensor_type = ir::AsTensorTypeLike(param->GetType());
      if (!tensor_type) continue;
      std::vector<VarPtr> valid_vars;
      std::set<const ir::Var*> seen;
      for (const auto& dim : ir::GetEffectiveTensorValidShape(*tensor_type)) {
        CollectVarsFromShapeExprImpl(dim, seen, valid_vars);
      }
      // Report the author's parameter name, not its SSA-renamed form: the
      // diagnostic points at DSL source the user can actually edit.
      std::string param_name = ir::auto_name::GetCompatibleBaseName(param->name_hint_);
      if (param_name.empty()) param_name = param->name_hint_;
      for (const auto& valid_var : valid_vars) {
        if (shape_bound.count(valid_var.get()) == 0) {
          fs_->views.valid_shape_symbol_origin.emplace(valid_var.get(), param_name);
        }
      }
    }
  }

  // Reserve %argN names upfront so NewNamedTemp never collides with them
  for (size_t i = 0; i < func->params_.size(); i++) {
    fs_->core.used_ssa_names.insert("arg" + std::to_string(i));
  }
  // Reserve extra %argN slots for generated trailing signature args
  // (``dyn_vars`` computed at the top of GenerateFunction). Explicit
  // CommCtxType params are already included in func->params_.
  for (size_t i = 0; i < dyn_vars.size(); i++) {
    fs_->core.used_ssa_names.insert("arg" + std::to_string(func->params_.size() + i));
  }

  fs_->tile.tile_storage_plan = std::make_shared<const TileStoragePlan>(
      PrepareTileStorage(*func, emit_tile_addr_, mx_scale_payloads,
                         [this](DataType dtype) { CheckIncoreDataTypeSupport(dtype); }));
  const auto& storage = *fs_->tile.tile_storage_plan;
  fs_->tile.var_to_memref = storage.var_to_memref;

  // Hidden parameters must match the arguments forwarded by the Python wrapper.
  const auto abi = backend::AnalyzeAscendKernelAbi(func, *backend_);
  const auto& ffts_workspace_vars = storage.ffts_workspace_vars;
  const auto parameters = PrepareEntryParameters(*func, /*buffer_ir=*/false, ffts_workspace_vars);
  if (abi.uses_sdma_workspace) {
    fs_->core.used_ssa_names.insert("arg" + std::to_string(func->params_.size() + dyn_vars.size()));
  }
  if (abi.uses_raw_dispatch_args) {
    fs_->core.used_ssa_names.insert("__pypto_deferred_raw_args");
  }
  if (abi.uses_l2_cache_offset) {
    fs_->core.used_ssa_names.insert("__pypto_l2_cache_offset");
  }
  if (abi.uses_spmd_block_ops) {
    fs_->core.used_ssa_names.insert("__pypto_spmd_block_idx");
    fs_->core.used_ssa_names.insert("__pypto_spmd_block_num");
  }
  if (abi.uses_subblock_param) {
    fs_->core.used_ssa_names.insert("__pypto_spmd_subblock_idx");
  }

  // Allocate SSA names in assignment order, sharing the representative's original
  // handle for every member of an address-less storage group.
  fs_->tile.storage_group_names.resize(storage.storage_groups.size());
  for (const auto& entry : storage.tile_var_allocs) {
    std::string ssa_name;
    if (emit_tile_addr_) {
      ssa_name = NewNamedTemp(entry.var->name_hint_);
    } else {
      auto& shared = fs_->tile.storage_group_names[entry.storage_group_index];
      if (shared.empty()) shared = NewNamedTemp(entry.var->name_hint_);
      ssa_name = shared;
    }
    BindVarToMlir(entry.var, ssa_name);
    RegisterTileBufType(ssa_name, entry.alloc_spec.type_str, entry.tile_type);
    fs_->tile.memref_to_mlir.try_emplace(entry.base_ptr, ssa_name);
  }

  // ``dyn_vars`` was computed at the top of GenerateFunction; it carries the
  // trailing %argN: index parameters in first-seen order.

  // Collect ordered DistributedTensor params and their materialized CommCtx
  // params (both in IR-param order) so get_comm_ctx aliases can resolve to the
  // explicit ctx pointer argument.
  std::vector<VarPtr> dist_tensor_params;
  std::vector<VarPtr> comm_ctx_params;
  for (const auto& param : func->params_) {
    if (As<ir::DistributedTensorType>(param->GetType())) {
      dist_tensor_params.push_back(param);
    } else if (ir::IsA<ir::CommCtxType>(param->GetType())) {
      comm_ctx_params.push_back(param);
    }
  }

  stream_ << "  func.func @" << func->name_ << "(";

  bool first_param = true;
  for (size_t i = 0; i < parameters.abi_order.size(); ++i) {
    const auto& param = parameters.abi_order[i];
    const auto name = "%arg" + std::to_string(i);
    BindVarToMlir(param, name);
    if (!first_param) stream_ << ", ";
    first_param = false;
    stream_ << name << ": ";
    if (auto tensor_type = ir::AsTensorTypeLike(param->GetType())) {
      if (ffts_workspace_vars.count(param.get()) > 0) {
        auto extent = As<ir::ConstInt>(tensor_type->shape_[0]);
        INTERNAL_CHECK_SPAN(extent && tensor_type->dtype_ == DataType::INT64, param->span_)
            << "FFTS workspace must be a statically sized INT64 tensor";
      }
      stream_ << "!pto.ptr<" << GetTypeString(tensor_type->dtype_) << ">";
    } else if (auto scalar_type = As<ScalarType>(param->GetType())) {
      stream_ << GetTypeString(scalar_type->dtype_);
    } else if (ir::IsA<ir::CommCtxType>(param->GetType())) {
      stream_ << "!pto.ptr<i64>";
    } else if (auto tile_type = As<ir::TileType>(param->GetType());
               tile_type && tile_type->memory_space_ == ir::MemorySpace::Vec) {
      CHECK_SPAN(emit_tile_addr_, param->span_)
          << "Caller-owned Tile parameters require PyPTO memory planning (PTO level3); "
             "use Tensor parameters with tile.load for PTOAS memory planning";
      stream_ << "!pto.ptr<" << GetTypeString(tile_type->dtype_) << ", ub>";
    } else {
      stream_ << "!pto.ptr<f32>";
    }
  }

  // Pair each DistributedTensor param with its explicit CommCtxType param (in
  // IR-param order). The runtime CommContext is passed as a GM ``uint64_t*``
  // (see ``runtime/src/common/platform_comm/comm_context.h``); codegen indexes
  // its fields via ``pto.load`` and the ``comm_layout::k*`` constants.
  INTERNAL_CHECK_SPAN(dist_tensor_params.size() == comm_ctx_params.size(), func->span_)
      << "PTOCodegen: function '" << func->name_ << "' has " << dist_tensor_params.size()
      << " DistributedTensor params but " << comm_ctx_params.size()
      << " CommCtxType params; run MaterializeDistTensorCtx before PTO codegen";
  for (size_t i = 0; i < dist_tensor_params.size(); ++i) {
    fs_->abi.dist_tensor_to_ctx[GetVarKey(dist_tensor_params[i])] = GetVarName(comm_ctx_params[i]);
  }

  // Append trailing index parameters for each unique dynamic dimension variable
  size_t next_arg_idx = func->params_.size();
  for (const auto& dyn_var : dyn_vars) {
    std::string arg_name = "%arg" + std::to_string(next_arg_idx++);
    stream_ << ", " << arg_name << ": index";
    BindVarToMlir(dyn_var, arg_name);
  }

  // Deferred completion and async URMA transfers both need the scheduler-owned
  // AsyncCtx, which is reachable only from kernel_entry's raw dispatch args.
  // Keep this hidden ABI before other runtime-owned arguments; the Python
  // wrapper mirrors the order exactly.
  if (abi.uses_raw_dispatch_args) {
    if (!first_param) stream_ << ", ";
    first_param = false;
    fs_->abi.deferred_completion_raw_args_ssa = "%__pypto_deferred_raw_args";
    stream_ << fs_->abi.deferred_completion_raw_args_ssa << ": !pto.ptr<i64>";
  }

  // Append the hidden SDMA workspace pointer after user-derived arguments and
  // before SPMD identity params. The Python wrapper mirrors this exact order.
  if (abi.uses_sdma_workspace) {
    if (!first_param) stream_ << ", ";
    first_param = false;
    fs_->abi.sdma_workspace_arg_ssa = "%arg" + std::to_string(next_arg_idx++);
    stream_ << fs_->abi.sdma_workspace_arg_ssa << ": !pto.ptr<i8>";
  }

  // Append the device L2 no-cache alias offset after the SDMA workspace and
  // before the SPMD identity params. Both are runtime-owned values the kernel
  // wrapper reads out of the dispatch payload, so they stay adjacent; the
  // Python wrapper mirrors this exact order.
  if (abi.uses_l2_cache_offset) {
    if (!first_param) stream_ << ", ";
    fs_->abi.l2_cache_offset_arg = "%__pypto_l2_cache_offset";
    stream_ << fs_->abi.l2_cache_offset_arg << ": i64";
  }

  // Append SPMD identity params after the dynamic-dim and SDMA workspace args,
  // in canonical order (block_idx, block_num, subblock_idx). Each is appended
  // independently based on the ops the function actually uses; the Python
  // kernel wrapper mirrors this exact order when forwarding the call args.
  // Named SSAs make the synthetic origin obvious in the emitted MLIR and let
  // lowerings refer to them via PTOCodegen::GetSpmd{Block,Subblock}*ArgSSA().
  if (abi.uses_spmd_block_ops) {
    fs_->abi.spmd_block_idx_arg = "%__pypto_spmd_block_idx";
    fs_->abi.spmd_block_num_arg = "%__pypto_spmd_block_num";
    stream_ << ", " << fs_->abi.spmd_block_idx_arg << ": i32, " << fs_->abi.spmd_block_num_arg << ": i32";
  }
  if (abi.uses_subblock_param) {
    fs_->abi.spmd_subblock_idx_arg = "%__pypto_spmd_subblock_idx";
    stream_ << ", " << fs_->abi.spmd_subblock_idx_arg << ": i32";
  }

  stream_ << ")";
  switch (func->func_type_) {
    case ir::FunctionType::AIC:
      stream_ << " attributes {pto.kernel_kind = #pto.kernel_kind<cube>}";
      break;
    case ir::FunctionType::AIV:
      // The native ABI needs an entry marker for PTOAS to package a launch stub.
      stream_ << " attributes {" << (native_sort_entry ? "pto.kernel, " : "")
              << "pto.kernel_kind = #pto.kernel_kind<vector>}";
      break;
    default:
      // Other function types like InCore are not expected here and have no kernel_kind.
      break;
  }
  stream_ << " {\n";
  indent_level_++;
  fs_->core.constants_indent = GetIndent();

  // Reserve address constants in IR order, including offsets of shared storage.
  if (emit_tile_addr_) {
    for (const auto& entry : storage.tile_var_allocs) {
      if (auto offset = As<ir::ConstInt>(ir::GetDefinedMemRef(entry.tile_type)->byte_offset_)) {
        GetOrEmitConstant(offset->value_, offset->dtype());
      }
    }
  }

  // Decide which declared multi-slot allocations become ptoas multi-buffer
  // regions. Runs here, after the constants indent is set (the region's shared
  // valid extent is emitted as constants) and before the body walk, which reads
  // the plan when it lowers each slot.
  PlanMultiBufferRegions(func);

  // Parameters are already bound; non-param tile vars are bound above in per-var SSA binding

  for (const auto& var : func->params_) {
    if (auto tensor_type = ir::AsTensorTypeLike(var->GetType())) {
      // Skip tensor view for GM slot buffer workspace parameter (raw pointer, no view needed)
      if (var->name_hint_ == "__gm_pipe_buffer") {
        RecordGMSlotBufferSSA(GetVarName(var), tensor_type->dtype_);
        continue;
      }
      if (ffts_workspace_vars.count(var.get()) > 0) continue;
      // LegalizeMxScaleTensorViews keeps MX TensorTypes in logical rank-2 form;
      // bind a parameter view like NZ so EmitMakeTensorViews / tile.load share
      // the same make_tensor_view (no hand-rolled EmitMxPhysicalView).
      RegisterBasePtr(var, GetVarName(var));
      std::string tensor_view = NewNamedTemp(var->name_hint_ + "_view");
      BindTensorView(var, tensor_view);
      // Remember the base pointer so mid-body pl.read/pl.write resolve to !pto.ptr
      // even after a slice-assign rebinds the var to its tensor_view.

      for (const auto& j : tensor_type->shape_) {
        if (As<ir::ConstInt>(j)) {
          GetOrEmitConstant(GetConstIntValue(j), DataType::INDEX);
        }
      }
      // Pre-emit stride constants: use explicit tensor_view_.stride if available,
      // otherwise fall back to shape-based stride computation.
      bool has_explicit_stride =
          tensor_type->tensor_view_.has_value() && !tensor_type->tensor_view_->stride.empty();
      if (has_explicit_stride) {
        for (const auto& s : tensor_type->tensor_view_->stride) {
          if (As<ir::ConstInt>(s)) {
            GetOrEmitConstant(GetConstIntValue(s), DataType::INDEX);
          }
        }
      } else if (tensor_type->shape_.size() == 2) {
        if (As<ir::ConstInt>(tensor_type->shape_[1])) {
          GetOrEmitConstant(GetConstIntValue(tensor_type->shape_[1]), DataType::INDEX);
        }
        GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX);
      } else {
        // 1-D and N-D (N>2): pre-emit constant 1 (innermost stride). For N>2,
        // other strides are computed dynamically via arith.muli in
        // EmitMakeTensorViews to support dynamic dims.
        GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX);
      }
    }
  }

  // The body is generated before the prologue. Expose the planned layouts to its transfers now.
  for (const auto& view : parameters.views) {
    const auto& name = fs_->views.tensor_to_view.at(GetVarKey(view.parameter));
    fs_->views.parameter_view_layouts.emplace(name, view.layout);
  }

  auto saved_stream = std::move(stream_);
  stream_ = std::move(fs_->core.body_section);

  // Vec Tile arguments denote caller-owned UB storage. Build the materialized
  // handle PTOAS needs for both tile ops and tile_buf_addr.
  // These addresses must not enter the allocator's pool of owned allocations.
  for (const auto& param : func->params_) {
    if (auto it = storage.param_tile_allocs.find(param.get()); it != storage.param_tile_allocs.end()) {
      const auto& tile_type = it->second.tile_type;
      SpanScope param_loc(this, ParameterPrologueSpan(*func, *param));
      const auto ptr = GetVarName(param);
      const auto addr = NewNamedTemp(param->name_hint_ + "_addr");
      Emit(addr + " = pto.castptr " + ptr + " : !pto.ptr<" + GetTypeString(tile_type->dtype_) +
           ", ub> -> i64");
      const auto fields = EmitAllocTileOperands(it->second, &param->span_);
      const auto handle = NewNamedTemp(param->name_hint_ + "_tile");
      Emit(handle + " = pto.alloc_tile addr = " + addr + " valid_row = " + fields.valid_row_ssa +
           " valid_col = " + fields.valid_col_ssa + " : " + fields.type_str);
      BindVarToMlir(param, handle);
      RegisterTileBufType(handle, fields.type_str, tile_type);
      RegisterMutableTileName(handle);
    }
  }

  if (func->body_) {
    VisitStmt(func->body_);
  }

  ValidateFixpipeWritebackShapes();
  ValidateFixpipeInsertShapes();

  // A later textual update may execute before an insertion on a loop backedge.
  // Check every potentially nonempty update to the consumed descriptor. An
  // aligned write in another branch must not erase an unsafe possibility.
  for (const auto& node : fs_->shape.shape_nodes) {
    const auto insert = fs_->shape.nz_insert_sources.find(node.descriptor);
    if (insert == fs_->shape.nz_insert_sources.end()) continue;
    const auto& [column_block, span] = insert->second;
    CHECK_SPAN(backend::IsValidA5NZInsertWindow(node.shape, column_block), span)
        << "tile.assemble: A5 NZ Vec->Mat insertion requires every valid column update for a potentially "
           "nonempty source window (including updates through aliases) to be a compile-time multiple of "
        << column_block << ", spanning at most " << backend::kMaxA5NZInsertPanels << " NZ panels";
  }

  if (!fs_->cross_core.vf_received_tiles.empty()) {
    CHECK_SPAN(!fs_->tile.has_explicit_pipe_flags, func->span_)
        << "VF C2V capture requires automatic caller synchronization; explicit pipe flags disable it";
    // EVENT insertion still orders the GM store before TFREE in a caller with manual tokens.
    // The Buffer-ID allocator skips that caller, leaving the FIFO credit unprotected.
    CHECK_SPAN(!fs_->tile.has_manual_buffer_tokens ||
                   !func->GetAttr<bool>(ir::cross_core_pipe::kAttrPtoasBufferIdSync, false),
               func->span_)
        << "VF C2V capture with manual buffer tokens requires sync_strategy=passes.AutoSyncStrategy.EVENT "
           "and ptoas_buffer_id_sync=False on both peers so PTOAS can order the FIFO release";
  }
  std::string body_content = stream_.str();

  // Render the prologue before flushing constants so constants unique to a
  // shape/stride expression (e.g. the 2 in M * 2) are declared before use.
  stream_.str("");
  stream_.clear();
  EmitMakeTensorViews(parameters.views);
  SpanScope prologue_loc(this, &func->span_);
  EmitExtraAllocTiles();
  std::string prologue_content = stream_.str();

  stream_ = std::move(saved_stream);

  stream_ << fs_->core.constants_section.str();
  stream_ << prologue_content;
  stream_ << body_content;
  stream_ << GetIndent() << "return\n";

  indent_level_--;
  stream_ << "  }\n";
}

static std::string LayoutSpelling(ir::TensorLayout layout) {
  auto spelling = ir::TensorLayoutToString(layout);
  std::transform(spelling.begin(), spelling.end(), spelling.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return spelling;
}

std::string PTOCodegen::GetTensorViewLayoutAttr(ir::TensorLayout layout) {
  return ir::IsConvTensorLayout(layout) ? "" : " {layout = #pto.layout<" + LayoutSpelling(layout) + ">}";
}

void PTOCodegen::EmitMakeTensorViews(const std::vector<TensorParameterView>& views) {
  for (const auto& view : views) {
    const auto& param = view.parameter;
    SpanScope param_loc(this, ParameterPrologueSpan(*fs_->core.current_function, *param));
    const auto& tensor_type = view.type;
    const auto& tensor_view = fs_->views.tensor_to_view.at(GetVarKey(param));
    const size_t rank = tensor_type->shape_.size();
    auto emit_index = [&](const ExprPtr& expr) {
      if (const auto constant = As<ir::ConstInt>(expr)) {
        return GetOrEmitConstant(constant->value_, DataType::INDEX);
      }
      return EmitCastToIndex(expr, GetExprAsCode(expr));
    };

    std::vector<std::string> shape_dim_names;
    shape_dim_names.reserve(rank);
    for (const auto& dim : tensor_type->shape_) shape_dim_names.push_back(emit_index(dim));

    std::vector<std::string> stride_names(rank);
    using ShapeDim = TensorParameterView::ShapeDim;
    for (const auto& stride : view.strides) {
      auto& result = stride_names[stride.axis];
      if (const auto* expr = std::get_if<ExprPtr>(&stride.value)) {
        result = emit_index(*expr);
      } else if (const auto* dim = std::get_if<ShapeDim>(&stride.value)) {
        result = shape_dim_names[dim->axis];
      } else {
        const auto& product = std::get<TensorParameterView::Product>(stride.value);
        const auto* lhs_dim = std::get_if<ShapeDim>(&product.lhs);
        const auto& lhs =
            lhs_dim ? shape_dim_names[lhs_dim->axis] : stride_names[std::get<size_t>(product.lhs)];
        result = NewNamedTemp(param->name_hint_ + "_s" + std::to_string(stride.axis));
        Emit(result + " = arith.muli " + lhs + ", " + shape_dim_names[product.rhs_shape_axis] + " : index");
      }
    }

    // Buffer the statement so Emit() writes it as one line.
    std::ostringstream view_line;
    view_line << tensor_view << " = pto.make_tensor_view ";
    view_line << GetVarName(param);

    // PTOAS v0.67 expects packed FP4 GM views in carrier units, as in the IR.
    // Its load/store lowering converts transfer descriptors to nibble units.
    view_line << ", shape = [";
    for (size_t j = 0; j < rank; ++j) {
      if (j > 0) view_line << ", ";
      view_line << shape_dim_names[j];
    }
    view_line << "],";

    // Emit strides.
    view_line << " strides = [";
    for (size_t j = 0; j < rank; ++j) {
      if (j > 0) view_line << ", ";
      view_line << stride_names[j];
    }
    view_line << "]";

    view_line << GetTensorViewLayoutAttr(view.layout);
    view_line << " : " << GetTensorViewTypeString(tensor_type.get());
    Emit(view_line.str());
  }
}

std::string PTOCodegen::EmitTileByteAddress(const ir::ExprPtr& offset) {
  auto ssa = GetExprAsCode(offset);
  const auto scalar = As<ScalarType>(offset->GetType());
  CHECK(scalar && (scalar->dtype_.IsInt() || scalar->dtype_ == DataType::INDEX))
      << "alloc_tile addr operand must be integer or index typed";
  if (scalar->dtype_ == DataType::INT64) return ssa;
  const auto wide = NewTemp();
  Emit(wide + " = arith.index_cast " + ssa + " : " + GetTypeString(scalar->dtype_) + " to i64");
  return wide;
}

PTOCodegen::AllocTileOperands PTOCodegen::EmitTileValidShapeOperands(const TileAllocSpec& spec) {
  AllocTileOperands operands;
  operands.type_str = spec.type_str;
  operands.tile_type = spec.tile_type;
  if (spec.valid_row_expr) operands.valid_row_ssa = EmitArithOperand(spec.valid_row_expr, "index");
  if (spec.valid_col_expr) operands.valid_col_ssa = EmitArithOperand(spec.valid_col_expr, "index");
  return operands;
}

PTOCodegen::AllocTileOperands PTOCodegen::EmitAllocTileOperands(const TileAllocSpec& spec,
                                                                const ir::Span* span) {
  spec.CheckDeferredExtents(span);
  // A selected software-pipeline slot can have a static view type. Region
  // planning establishes this after storage preparation.
  auto operands = UsesSoftwarePipelineViewType(spec.tile_type)
                      ? EmitTileValidShapeOperands(
                            spec.WithTypeString(GetViewTileBufTypeStringFromTileType(spec.tile_type)))
                      : EmitTileValidShapeOperands(spec);
  switch (spec.addr_kind) {
    case TileAllocSpec::AddrKind::kMemRefByteOffset:
      if (auto offset = As<ir::ConstInt>(spec.byte_offset_expr)) {
        operands.addr_ssa = GetOrEmitConstant(offset->value_, DataType::INT64);
      } else {
        operands.addr_ssa = EmitTileByteAddress(spec.byte_offset_expr);
      }
      break;
    case TileAllocSpec::AddrKind::kMxScaleDerived:
      INTERNAL_CHECK(span) << "Internal error: MX scale allocation requires its definition span";
      operands.addr_ssa = EmitMxScaleAddress(spec.mx_payload_var, *span);
      break;
    case TileAllocSpec::AddrKind::kNone:
      break;
  }
  return operands;
}

namespace {
/// One allocation's slots, accumulated over every tile bound to it. `blocker`
/// is empty while the allocation can still become a region, and otherwise says
/// what stopped it — the author has to hear that, because under this planner a
/// slotted declaration has no fallback that keeps its slots apart.
struct SlotRegionPlan {
  uint64_t count = 1;
  TileTypeComponents components;
  /// The valid extent every slot must share, taken from the reference tile.
  /// Held as plain values plus a flag rather than an optional: `blocker` is what
  /// decides whether they are usable, and an optional here reads as if a null
  /// extent were a state the emission below has to handle.
  bool has_extents = false;
  int64_t valid_row = 0;
  int64_t valid_col = 0;
  ir::VarPtr first_tile;      ///< Diagnostic anchor: the first tile seen
  ir::VarPtr reference_tile;  ///< The first slot-selecting tile: geometry
  std::string blocker;
  std::optional<int64_t> base_address;
};

struct MultiBufferPlan {
  std::vector<std::pair<const ir::Var*, SlotRegionPlan>> regions;
  std::set<const ir::Expr*> unsigned_remainders;
  bool addressed_subviews = false;
};

MultiBufferPlan BuildMultiBufferPlan(const FunctionPtr& func, const TileStoragePlan& storage,
                                     const backend::Backend& backend, bool addressed) {
  MultiBufferPlan plan;
  bool use_addressed_slots = false;
  if (addressed) {
    // Runtime/predicated schedules use the ordinary shared-parent/subview
    // API; co-live static slots select the same safe representation below.
    // Do not encode a stronger event contract using private backend attributes.
    class SlotSyncScope : public ir::IRVisitor {
     public:
      bool addressed = false;
      void VisitStmt_(const ir::IfStmtPtr&) override { addressed = true; }
      void VisitStmt_(const ir::WhileStmtPtr&) override { addressed = true; }
      void VisitStmt_(const ir::ForStmtPtr& loop) override {
        if (!ir::transform_utils::EvalConstInt(loop->start_) ||
            !ir::transform_utils::EvalConstInt(loop->stop_) ||
            !ir::transform_utils::EvalConstInt(loop->step_)) {
          addressed = true;
        }
        ir::IRVisitor::VisitStmt_(loop);
      }
    } scope;
    scope.VisitStmt(func->body_);
    use_addressed_slots = scope.addressed;
  }

  TilePhiBaseCollector phi_collector;
  CoLiveSlotCollector colive_collector;
  ir::CanonicalSlotCollector canonical_collector;
  if (func->body_) {
    phi_collector.VisitStmt(func->body_);
    colive_collector.VisitStmt(func->body_);
    if (addressed || !colive_collector.bases.empty()) canonical_collector.VisitStmt(func->body_);
  }
  // PTOAS 0.64/0.65 mis-synchronize co-live prefetch slots even with static
  // trip counts (#1519). Parent subviews keep alias identity without relying
  // on the affected multi-tile startup/drain event calculation.
  if (addressed && !colive_collector.bases.empty()) use_addressed_slots = true;
  if (addressed) plan.unsigned_remainders = std::move(canonical_collector.remainders);

  std::map<const ir::Var*, SlotRegionPlan> candidates;
  std::vector<const ir::Var*> discovery_order;

  // Pass 1: find the slotted allocations, and take each one's geometry from the
  // first tile that actually *selects* a slot. A tile that binds the allocation
  // whole is still recorded (pass 2 rejects the allocation for it) but must not
  // supply the baseline — it names no slot, so its type says nothing about what
  // the slots hold. Reading geometry from whichever tile came first would also
  // make the outcome depend on discovery order.
  for (const auto& entry : storage.tile_var_allocs) {
    const auto& tile_var = entry.var;
    const auto& tile_type = entry.tile_type;
    auto memref = ir::GetDefinedMemRef(tile_type);
    if (memref->slot_count_ <= 1) continue;
    const ir::Var* base = memref->base_.get();
    auto [it, fresh] = candidates.try_emplace(base);
    SlotRegionPlan& candidate = it->second;
    if (fresh) {
      discovery_order.push_back(base);
      candidate.first_tile = tile_var;
      // Count comes from any binding — they all read it off one declaration, and
      // InitMemRef has already rejected a disagreement — so the diagnostic below
      // states the declared count even when no tile selects a slot.
      candidate.count = memref->slot_count_;
    }
    if (candidate.reference_tile || !memref->slot_index_.has_value() || !*memref->slot_index_) continue;
    // A multi-buffer region's slots bypass ordinary alloc_tile validation:
    // the whole region is emitted as one `pto.alloc_multi_tile` by
    // EmitMultiBufferRegionAllocs, which takes only the rendered strings. Run
    // the flat-extent check on the reference tile, which describes every slot,
    // so a slotted tile gets the same PyPTO diagnostic as a plain one instead
    // of reaching PTOAS. (The boxed-extent rule has the same gap here, but it
    // predates this check and widening it is not this change's business.)
    CheckFlatTileExtents(*tile_type, ExtractTileTypeInfo(*tile_type, DataTypeToMLIR(tile_type->dtype_)),
                         &tile_var->span_);
    candidate.components = SlotTileComponents(tile_type, DataTypeToMLIR(tile_type->dtype_), addressed);
    const auto reference_extents = ir::StaticSlotValidExtents(tile_type);
    candidate.has_extents = reference_extents.has_value();
    candidate.valid_row = candidate.has_extents ? reference_extents->first : 0;
    candidate.valid_col = candidate.has_extents ? reference_extents->second : 0;
    candidate.reference_tile = tile_var;
  }
  if (candidates.empty()) return plan;

  // Pass 2: every tile on a slotted allocation has to select a slot of the same
  // type — ptoas requires `multi_tile_get`'s result to equal the region's slot
  // type, and a user that selects no slot (a view of the region, an unsubscripted
  // binding) wants an address the region hands out to nobody.
  for (const auto& entry : storage.tile_var_allocs) {
    const auto& tile_var = entry.var;
    const auto& tile_type = entry.tile_type;
    auto memref = ir::GetDefinedMemRef(tile_type);
    auto it = candidates.find(memref->base_.get());
    if (it == candidates.end()) continue;
    SlotRegionPlan& candidate = it->second;
    if (!candidate.blocker.empty()) continue;  // first reason wins
    const auto support = backend::CheckAscendIncoreDataTypeSupport(
        backend.RequireExtension<backend::AscendTargetSpec>(), tile_type->dtype_);
    CHECK(support.status == backend::OpSupportStatus::Supported) << support.reason;
    const auto components = SlotTileComponents(tile_type, DataTypeToMLIR(tile_type->dtype_), addressed);
    const auto extents = ir::StaticSlotValidExtents(tile_type);
    const bool static_extents = extents.has_value();
    const int64_t tile_valid_row = static_extents ? extents->first : 0;
    const int64_t tile_valid_col = static_extents ? extents->second : 0;

    if (!memref->slot_index_.has_value() || !*memref->slot_index_) {
      candidate.blocker = "tile '" + tile_var->name_hint_ + "' binds it without selecting a slot";
    } else if (memref->slot_count_ != candidate.count) {
      candidate.blocker = "its tiles disagree on how many slots it has";
    } else if (candidate.count > ir::kMaxRotatingSlots) {
      candidate.blocker = "ptoas supports " + std::to_string(ir::kMinRotatingSlots) + " to " +
                          std::to_string(ir::kMaxRotatingSlots) + " slots, and it declares " +
                          std::to_string(candidate.count);
    } else if ((tile_type->memory_space_ !=
                    As<TileType>(candidate.reference_tile->GetType())->memory_space_ ||
                SlotLayoutKey(components) != SlotLayoutKey(candidate.components)) &&
               !(addressed && candidate.reference_tile &&
                 ir::TileBufSignature::FromTileType(*tile_type)
                     .IsFullSlotAlias(ir::TileBufSignature::FromTileType(
                         *As<TileType>(candidate.reference_tile->GetType()))))) {
      candidate.blocker = "its slots hold differently shaped tiles, and ptoas slots are uniform";
    } else if (!static_extents || !candidate.has_extents) {
      // Either this tile or the reference slot has a runtime extent; name the one
      // that does, since that is the annotation to change.
      const auto& offender = static_extents ? candidate.reference_tile : tile_var;
      candidate.blocker = "tile '" + offender->name_hint_ +
                          "' has a runtime valid shape, and a region declares one static extent for "
                          "all its slots";
    } else if ((tile_valid_row != candidate.valid_row || tile_valid_col != candidate.valid_col) &&
               !(addressed && ir::TileBufSignature::FromTileType(*tile_type)
                                  .IsFullSlotAlias(ir::TileBufSignature::FromTileType(
                                      *As<TileType>(candidate.reference_tile->GetType()))))) {
      candidate.blocker = "its slots declare different valid shapes (" + std::to_string(candidate.valid_row) +
                          "x" + std::to_string(candidate.valid_col) + " and " +
                          std::to_string(tile_valid_row) + "x" + std::to_string(tile_valid_col) +
                          "), and a region declares one valid extent for all of them";
    } else if (!ir::IsMultiBufferSpace(tile_type->memory_space_)) {
      candidate.blocker = "ptoas multi-buffer covers the Vec, Mat and Acc memory spaces only";
    } else if (phi_collector.bases.count(memref->base_.get()) != 0) {
      candidate.blocker = "one of its slots is carried out of an if or a loop as a phi";
    } else if (colive_collector.bases.count(memref->base_.get()) != 0 &&
               ((addressed ? !use_addressed_slots
                           : colive_collector.may_read_previous_iteration.count(memref->base_.get()) != 0) ||
                canonical_collector.unsupported_bases.count(memref->base_.get()) != 0)) {
      candidate.blocker =
          "two of its slots are live at once inside a loop, and ptoas mis-synchronizes one form of "
          "that — a slot filled an iteration ahead of its read — into wrong data or a device hang "
          "(hw-native-sys/PTOAS#1519). Use one slot per iteration or fill both complementary "
          "slots with unconditional loads or fresh matmuls before consuming them in that iteration";
    }

    if (addressed && candidate.blocker.empty()) {
      const auto space = *tile_type->memory_space_;
      const auto size = ir::utils::StaticPhysicalAllocationBytes(tile_type, space, backend);
      const auto alignment = backend.GetMemAlignment(space);
      const auto base = FixedMultiBufferBase(memref);
      // Start with the flat Vec representation used by the software-pipeline
      // lowering. Packed carriers and matrix padding need a separate stride proof.
      const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile_type);
      if (space != ir::MemorySpace::Vec || tile_type->dtype_.GetBit() < 8 ||
          view.slayout != ir::TileLayout::none_box || !size || *size != memref->size_ || !base ||
          (alignment > 0 &&
           (static_cast<uint64_t>(*base) % alignment != 0 || memref->size_ % alignment != 0))) {
        candidate.blocker = "its addressed slot stride or region base cannot be represented exactly";
      } else if (candidate.base_address && *candidate.base_address != *base) {
        candidate.blocker = "its slots do not share one fixed region base";
      } else {
        candidate.base_address = base;
      }
    }
  }

  for (const ir::Var* base : discovery_order) {
    SlotRegionPlan& candidate = candidates.at(base);
    // Ordinary addressed regions retain their per-tile representation. A verified
    // software schedule also requires slot identity for asynchronous dependencies.
    if (addressed && !candidate.blocker.empty()) {
      CHECK_SPAN(!canonical_collector.verified_bases.count(base), candidate.first_tile->span_)
          << "Software pipeline slot representation is unsupported for region '" << base->name_hint_
          << "': " << candidate.blocker << ". Slot identity is required for asynchronous synchronization.";
      LOG_DEBUG << "Addressed multi-buffer '" << base->name_hint_
                << "' retained individual tiles: " << candidate.blocker;
      continue;
    }
    // Degrading to one alloc_tile per slot would silently undo the separation the
    // author declared — ptoas would be free to plan the slots on top of each
    // other. Say what is unsupported instead.
    CHECK_SPAN(candidate.blocker.empty(), candidate.first_tile->span_)
        << "The declared allocation 'pl.MemRef(\"" << base->name_hint_ << "\", slots=" << candidate.count
        << ")' cannot be lowered to a ptoas multi-buffer region because " << candidate.blocker
        << ". Under memory_planner=PTOAS the slots have no other way to stay apart — adjust the "
           "declaration, or compile with the default PyPTO memory planner.";

    plan.regions.emplace_back(base, std::move(candidate));
  }
  plan.addressed_subviews = use_addressed_slots;
  return plan;
}
}  // namespace

void PTOCodegen::PlanMultiBufferRegions(const FunctionPtr& func) {
  fs_->multi_buffer.multi_buffer_regions.clear();
  fs_->multi_buffer.multi_buffer_region_order.clear();

  INTERNAL_CHECK_SPAN(fs_->tile.tile_storage_plan, func->span_)
      << "Internal error: multi-buffer planning requires a tile storage plan";
  const auto& storage = *fs_->tile.tile_storage_plan;
  if (emit_tile_addr_ && !storage.has_software_pipeline_slots) return;

  auto plan = BuildMultiBufferPlan(func, storage, *backend_, emit_tile_addr_);
  if (emit_tile_addr_) fs_->core.unsigned_slot_remainders = std::move(plan.unsigned_remainders);
  for (const auto& [base, candidate] : plan.regions) {
    // The valid extent is stated once on the region: pass 2 established that every
    // slot agrees on it, and that it is static — the region is declared in the
    // function head, where a runtime extent's SSA value is not yet in scope.
    MultiBufferRegion region;
    if (candidate.base_address) {
      region.addr_ssa = GetOrEmitConstant(*candidate.base_address, DataType::INT64);
    }
    const auto region_valid = GetPtoTileCoordinates(
        *As<TileType>(candidate.reference_tile->GetType()),
        {std::make_shared<ir::ConstInt>(candidate.valid_row, DataType::INDEX, ir::Span::unknown()),
         std::make_shared<ir::ConstInt>(candidate.valid_col, DataType::INDEX, ir::Span::unknown())});
    region.valid_row_ssa = GetOrEmitConstant(As<ir::ConstInt>(region_valid[0])->value_, DataType::INDEX);
    region.valid_col_ssa = GetOrEmitConstant(As<ir::ConstInt>(region_valid[1])->value_, DataType::INDEX);
    region.count = candidate.count;
    const auto slot_type = As<TileType>(candidate.reference_tile->GetType());
    region.slot_type_str = emit_tile_addr_ ? GetViewTileBufTypeStringFromTileType(slot_type)
                                           : GetTileBufTypeStringFromTileType(slot_type);
    region.mtb_type_str = FormatMultiTileBufTypeString(region.slot_type_str, region.count);
    region.region_ssa = NewNamedTemp(base->name_hint_ + "_mb");
    if (plan.addressed_subviews) {
      const auto type = As<TileType>(candidate.reference_tile->GetType());
      const auto c = ExtractTileTypeInfo(*type, GetTypeString(type->dtype_));
      region.slot_elements = static_cast<int64_t>(ir::GetDefinedMemRef(type)->size_) /
                             static_cast<int64_t>(type->dtype_.GetBit() / 8);
      auto flat_type = [&](int64_t rows, int64_t columns) {
        return FormatTileBufTypeString("vec", c.dtype_str, rows, columns, ir::TileLayout::row_major,
                                       ir::TileLayout::none_box, 512, c.pad, c.compact, rows, columns);
      };
      // Full rows are contiguous subviews. Cropping columns would retain the
      // parent's pitch in PTOAS and prevent reshaping back to the tile.
      region.flat_slot_type_str = flat_type(1, region.slot_elements);
      region.parent_type_str = flat_type(static_cast<int64_t>(region.count), region.slot_elements);
    }

    fs_->multi_buffer.multi_buffer_regions.emplace(base, std::move(region));
    fs_->multi_buffer.multi_buffer_region_order.push_back(base);
  }
}

const PTOCodegen::MultiBufferRegion* PTOCodegen::GetMultiBufferRegion(const ir::MemRefPtr& memref) const {
  if (!memref || fs_->multi_buffer.multi_buffer_regions.empty()) return nullptr;
  auto it = fs_->multi_buffer.multi_buffer_regions.find(memref->base_.get());
  return it != fs_->multi_buffer.multi_buffer_regions.end() ? &it->second : nullptr;
}

bool PTOCodegen::TryEmitMultiTileGet(const ir::TileTypePtr& type, const std::string& tile_buf,
                                     const ir::Span& span) {
  const auto memref = ir::GetDefinedMemRef(type);
  const MultiBufferRegion* region = GetMultiBufferRegion(memref);
  if (region == nullptr) return false;

  // Eligibility already established that every tile on this allocation selects a
  // slot, so a missing index here is a planning bug, not an unsupported program.
  INTERNAL_CHECK_SPAN(memref->slot_index_.has_value() && *memref->slot_index_, span)
      << "Internal error: MemRef on multi-buffer region '" << memref->base_->name_hint_
      << "' carries no slot index";
  ExprPtr slot_index = *memref->slot_index_;
  std::string region_ssa = region->region_ssa;
  // ptoas reads the slot as an `index` SSA and matches its affine form (`iv % N`,
  // `(iv ± c) % N`, a constant) to decide whether two accesses can touch the same
  // slot. Passing the index itself — not the byte offset InitMemRef derived from
  // it — is what keeps that analysis, and with it the per-slot event ids.
  std::string slot_ssa;
  if (auto const_index = As<ir::ConstInt>(slot_index)) {
    slot_ssa = GetOrEmitConstant(const_index->value_, DataType::INDEX);
  } else {
    // Check the type before lowering: GetExprAsCode already writes the expression
    // out, so a rejection after it would leave dead code in the stream.
    auto scalar_type = As<ScalarType>(slot_index->GetType());
    CHECK_SPAN(scalar_type && (scalar_type->dtype_.IsInt() || scalar_type->dtype_ == DataType::INDEX), span)
        << "A slot index must be an integer or index expression, got "
        << (scalar_type ? GetTypeString(scalar_type->dtype_) : std::string("a non-scalar"));
    if (fs_->core.unsigned_slot_remainders.count(slot_index.get()) != 0) {
      auto mod = As<ir::FloorMod>(slot_index);
      ExprPtr induction = mod->left_;
      int64_t offset = 0;
      if (auto add = As<ir::Add>(induction)) {
        offset = As<ir::ConstInt>(add->right_)->value_;
        induction = add->left_;
      }
      const auto key = std::make_tuple(induction.get(), offset, As<ir::ConstInt>(mod->right_)->value_);
      auto found = fs_->multi_buffer.slot_index_ssa.find(key);
      if (found != fs_->multi_buffer.slot_index_ssa.end()) {
        slot_ssa = found->second;
      } else {
        // The scalar emitter owns operand conversion and the proven unsigned
        // spelling; keep only slot-expression deduplication here.
        slot_ssa = GetExprAsCode(slot_index);
        fs_->multi_buffer.slot_index_ssa.emplace(key, slot_ssa);
      }
    } else {
      slot_ssa = GetExprAsCode(slot_index);
    }
    if (scalar_type->dtype_ != DataType::INDEX) {
      std::string idx = NewTemp();
      Emit(idx + " = arith.index_cast " + slot_ssa + " : " + GetTypeString(scalar_type->dtype_) +
           " to index");
      slot_ssa = idx;
    }
  }

  const auto result_type = GetTileBufTypeStringFromTileType(type);
  const auto& carrier_type =
      region->parent_type_str.empty() ? region->slot_type_str : region->flat_slot_type_str;
  const auto carrier = result_type == carrier_type ? tile_buf : NewNamedTemp("slot_carrier");
  if (region->parent_type_str.empty()) {
    Emit(carrier + " = pto.multi_tile_get " + region_ssa + "[" + slot_ssa + "] : " + region->mtb_type_str +
         " -> " + carrier_type);
  } else {
    const auto zero = GetOrEmitConstant(int64_t{0}, DataType::INDEX);
    Emit(carrier + " = pto.subview " + region_ssa + "[" + slot_ssa + ", " + zero + "] sizes [1, " +
         std::to_string(region->slot_elements) + "] : " + region->parent_type_str + " -> " + carrier_type);
    // A direct slot handle can retain the parent tile's native dimensions.
    if (carrier == tile_buf) fs_->tile.subview_ssas.insert(tile_buf);
  }
  if (carrier != tile_buf) {
    Emit(tile_buf + " = pto.treshape " + carrier + " : " + carrier_type + " -> " + result_type);
  }
  fs_->tile.ssa_to_tile_buf_type[tile_buf] = result_type;
  return true;
}

void PTOCodegen::EmitMultiBufferRegionAllocs() {
  for (const ir::Var* base : fs_->multi_buffer.multi_buffer_region_order) {
    const MultiBufferRegion& region = fs_->multi_buffer.multi_buffer_regions.at(base);
    // PyPTO owns a fixed region base; PTOAS planner mode omits the address.
    // Both extents are static and shared by every slot.
    // Region declarations are synthesized from the whole allocation rather than
    // one statement, so the base variable's span is the closest true source.
    SpanScope base_loc(this, &base->span_);
    if (!region.parent_type_str.empty()) {
      Emit(region.region_ssa + " = pto.alloc_tile addr = " + region.addr_ssa + " : " +
           region.parent_type_str);
      continue;
    }
    const std::string address = region.addr_ssa.empty() ? "" : " addr = " + region.addr_ssa;
    const auto valid_row = region.slot_type_str.find("v_row=?") != std::string::npos
                               ? " valid_row = " + region.valid_row_ssa
                               : "";
    const auto valid_col = region.slot_type_str.find("v_col=?") != std::string::npos
                               ? " valid_col = " + region.valid_col_ssa
                               : "";
    Emit(region.region_ssa + " = pto.alloc_multi_tile" + address + valid_row + valid_col + " : " +
         region.mtb_type_str);
  }
}

ir::VarPtr PTOCodegen::FindMultiTileInputAlias(const AssignStmtPtr& stmt) const {
  if (!emit_tile_addr_ || !fs_->tile.tile_storage_plan ||
      !fs_->tile.tile_storage_plan->has_software_pipeline_slots) {
    return nullptr;
  }
  auto result_type = ir::GetTileTypeWithMemRef(stmt->var_->GetType());
  auto call = As<ir::Call>(stmt->value_);
  if (!result_type || !call || !call->op_ || !ir::OpRegistry::GetInstance().IsRegistered(call->op_->name_)) {
    return nullptr;
  }
  auto result_memref = ir::GetDefinedMemRef(result_type);
  if (result_memref->slot_count_ <= 1) return nullptr;
  const auto& entry = ir::OpRegistry::GetInstance().GetEntry(call->op_->name_);
  if (!entry.IsInplaceSafe()) return nullptr;
  for (const auto index : entry.ForbidOutputAliasArgs()) {
    if (index >= call->args_.size()) continue;
    auto forbidden_type = ir::GetTileTypeWithMemRef(call->args_[index]->GetType());
    if (forbidden_type && ir::CompareBaseAddress(ir::GetDefinedMemRef(forbidden_type), result_memref) !=
                              ir::AddressRelation::kDifferent) {
      return nullptr;
    }
  }
  const auto result_signature = ir::TileBufSignature::FromTileType(*result_type);
  for (size_t i = 0; i < call->args_.size(); ++i) {
    if (entry.ForbidOutputAliasArgs().count(i)) continue;
    auto input = ir::AsVarLike(call->args_[i]);
    auto input_type = input ? ir::GetTileTypeWithMemRef(input->GetType()) : nullptr;
    if (!input_type || !ir::TileBufSignature::FromTileType(*input_type).IsFullSlotAlias(result_signature)) {
      continue;
    }
    auto input_memref = ir::GetDefinedMemRef(input_type);
    if (input_memref->size_ == result_memref->size_ &&
        ir::CompareBaseAddress(input_memref, result_memref) == ir::AddressRelation::kSame) {
      return input;
    }
  }
  return nullptr;
}

void PTOCodegen::EmitAllocTileForVar(const ir::VarPtr& tile_var,
                                     const std::shared_ptr<const ir::TileType>& tile_type) {
  auto var_key = GetVarKey(tile_var);
  if (!fs_->tile.emitted_tile_alloc_vars.insert(var_key).second) {
    return;
  }

  auto mlir_it = fs_->core.var_to_mlir.find(var_key);
  INTERNAL_CHECK_SPAN(mlir_it != fs_->core.var_to_mlir.end(), tile_var->span_)
      << "Tile var " << tile_var->name_hint_ << " not found in fs_->core.var_to_mlir";
  std::string tile_buf = mlir_it->second;

  // Views derived from caller-owned Vec Tiles retain the parameter backing.
  // Their view operation materializes a typed SSA view; allocating here would
  // silently redirect a later reg.load/store to compiler-owned storage.
  if (IsParameterBackedTile(tile_type)) return;

  // In PTOAS mode several vars may share one handle (in-place aliasing); emit
  // the alloc_tile only once per handle so the shared buffer has a single def.
  if (IsTileViewName(tile_buf) || !fs_->tile.emitted_tile_alloc_names.insert(tile_buf).second) {
    return;
  }
  fs_->tile.tile_alloc_scope[tile_buf] = fs_->tile.tile_alloc_scope_stack.back();

  // A slot of a declared multi-slot allocation is taken from its region rather
  // than allocated: one `pto.alloc_multi_tile` backs all N, and this use selects
  // one. Allocations with no eligible region keep ordinary addressed alloc_tile
  // lowering. An unsupported unaddressed declaration has already been rejected
  // by PlanMultiBufferRegions.
  INTERNAL_CHECK_SPAN(fs_->tile.tile_storage_plan, tile_var->span_)
      << "Internal error: alloc_tile requires a tile storage plan";
  const auto* entry = fs_->tile.tile_storage_plan->FindTileVarAlloc(tile_var.get());
  const auto& phis = fs_->tile.tile_storage_plan->if_return_tile_allocs;
  const auto phi = phis.find(tile_var.get());
  INTERNAL_CHECK_SPAN(entry || phi != phis.end(), tile_var->span_)
      << "Internal error: missing tile allocation plan for " << tile_var->name_hint_;
  const auto& spec = entry ? entry->alloc_spec : phi->second.logical_spec;
  if (!spec.mx_payload_var && TryEmitMultiTileGet(tile_type, tile_buf, tile_var->span_)) return;
  const auto fields = EmitAllocTileOperands(spec, &tile_var->span_);

  std::ostringstream line;
  line << tile_buf << " = pto.alloc_tile";
  if (!fields.addr_ssa.empty()) line << " addr = " << fields.addr_ssa;
  if (!fields.valid_row_ssa.empty()) line << " valid_row = " << fields.valid_row_ssa;
  if (!fields.valid_col_ssa.empty()) line << " valid_col = " << fields.valid_col_ssa;
  line << " : " << fields.type_str;
  Emit(line.str());

  RegisterTileBufType(tile_buf, fields.type_str, tile_type);
  RegisterMutableTileName(tile_buf);
  // A loop-local alloc_tile initializes the descriptor on every iteration.
  // Track all Cube operand allocations so an update inside only one branch
  // cannot obscure the allocation-time definition on other paths.
  const auto space = tile_type->GetMemorySpace();
  if (space == ir::MemorySpace::Left || space == ir::MemorySpace::Right || space == ir::MemorySpace::Acc ||
      space == ir::MemorySpace::Bias) {
    RecordTileShapeDefinition(tile_buf, ir::GetValidShape(tile_type));
  }
}

// ========================================================================
// Private helpers
// ========================================================================

std::string PTOCodegen::GetIndent() const { return std::string(static_cast<size_t>(indent_level_) * 2, ' '); }

void PTOCodegen::IncreaseIndent() {
  indent_level_++;
  const size_t scope = ++fs_->tile.next_tile_alloc_scope;
  fs_->tile.tile_alloc_scope_stack.push_back(scope);
  fs_->tile.active_tile_alloc_scopes.insert(scope);
}

void PTOCodegen::DecreaseIndent() {
  INTERNAL_CHECK(fs_->tile.tile_alloc_scope_stack.size() > 1)
      << "Internal error: unbalanced MLIR region exit";
  fs_->tile.active_tile_alloc_scopes.erase(fs_->tile.tile_alloc_scope_stack.back());
  fs_->tile.tile_alloc_scope_stack.pop_back();
  indent_level_--;
}

std::string PTOCodegen::GetOrEmitConstant(int64_t value, DataType dt) {
  auto key = std::make_pair(value, dt.Code());
  auto it = fs_->core.emitted_numeric_constants.find(key);
  if (it != fs_->core.emitted_numeric_constants.end()) return it->second;

  std::string mlir_type = GetTypeString(dt);
  // MLIR's arith.constant requires signless integer return types (upstream
  // ArithOps.cpp ConstantOp::verify). For unsigned dtypes, emit the constant
  // at the signless type and bridge to the unsigned type via
  // builtin.unrealized_conversion_cast; some consumer ops (e.g. pto.tci) in
  // turn require the operand type to match the destination dtype exactly.
  bool is_unsigned = dt.IsUnsignedInt() && !mlir_type.empty() && mlir_type[0] == 'u';
  std::string signless_type = is_unsigned ? mlir_type.substr(1) : mlir_type;
  std::string ssa_suffix = "_" + mlir_type;

  std::string ssa_id;
  if (value == 0) {
    ssa_id = "c0" + ssa_suffix;
  } else if (value < 0) {
    uint64_t mag = static_cast<uint64_t>(-(value + 1)) + 1;
    ssa_id = "cn" + std::to_string(mag) + ssa_suffix;
  } else {
    ssa_id = "c" + std::to_string(value) + ssa_suffix;
  }

  std::string name;
  if (!fs_->core.used_ssa_names.count(ssa_id)) {
    fs_->core.used_ssa_names.insert(ssa_id);
    name = "%" + ssa_id;
  } else {
    name = NewTemp();
  }

  if (is_unsigned) {
    std::string signless_name = NewTemp();
    fs_->core.constants_section << fs_->core.constants_indent << signless_name << " = arith.constant "
                                << value << " : " << signless_type << "\n";
    fs_->core.constants_section << fs_->core.constants_indent << name
                                << " = builtin.unrealized_conversion_cast " << signless_name << " : "
                                << signless_type << " to " << mlir_type << "\n";
  } else {
    fs_->core.constants_section << fs_->core.constants_indent << name << " = arith.constant " << value
                                << " : " << mlir_type << "\n";
  }
  fs_->core.emitted_numeric_constants[key] = name;
  return name;
}

std::string PTOCodegen::GetOrEmitConstant(double value, DataType dt) {
  int64_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  auto key = std::make_pair(bits, dt.Code());
  auto it = fs_->core.emitted_numeric_constants.find(key);
  if (it != fs_->core.emitted_numeric_constants.end()) return it->second;

  std::string mlir_type = GetTypeString(dt);
  std::string ssa_id = "cst";
  if (!fs_->core.emitted_numeric_constants.empty()) {
    ssa_id += "_" + std::to_string(fs_->core.emitted_numeric_constants.size());
  }
  std::string name;
  if (!fs_->core.used_ssa_names.count(ssa_id)) {
    fs_->core.used_ssa_names.insert(ssa_id);
    name = "%" + ssa_id;
  } else {
    name = NewTemp();
  }
  fs_->core.constants_section << fs_->core.constants_indent << name << " = arith.constant "
                              << FormatFloatConstant(value, dt) << " : " << mlir_type << "\n";
  fs_->core.emitted_numeric_constants[key] = name;
  return name;
}

std::string PTOCodegen::GetTileBufForMemRef(const MemRefPtr& memref) const {
  INTERNAL_CHECK(memref != nullptr) << "Internal error: null MemRef passed to GetTileBufForMemRef";
  auto it = fs_->tile.memref_to_mlir.find(memref->base_.get());
  INTERNAL_CHECK_SPAN(it != fs_->tile.memref_to_mlir.end(), memref->span_)
      << "Internal error: no MLIR mapping for MemRef base '" << memref->base_->name_hint_ << "'";
  return it->second;
}

bool PTOCodegen::IsParameterBackedTile(const std::shared_ptr<const ir::TileType>& tile_type) const {
  // Pipe-owned handles can legitimately omit MemRef; they are not Tile
  // parameters and must continue through their existing handle-based path.
  if (!fs_->tile.tile_storage_plan || !tile_type || !tile_type->memref_) return false;
  auto memref = *tile_type->memref_;
  return memref && fs_->tile.tile_storage_plan->IsParameterBackedBase(memref->base_.get());
}

std::string PTOCodegen::AllocNewTileBuf(const std::string& tile_buf_type_string, const std::string& name_hint,
                                        const std::string& addr_ssa, const std::string& valid_row_ssa,
                                        const std::string& valid_col_ssa) {
  std::string name = NewNamedTemp(name_hint);
  fs_->tile.extra_alloc_tiles.push_back(FunctionState::TileStorageState::ExtraAllocTile{
      name, tile_buf_type_string, addr_ssa, valid_row_ssa, valid_col_ssa});
  fs_->tile.ssa_to_tile_buf_type[name] = tile_buf_type_string;
  // Head declarations are ordinary allocations too; branch producers may
  // reuse this handle without going through EmitAllocTileForVar again.
  RegisterMutableTileName(name);
  fs_->tile.tile_alloc_scope[name] = 0;
  return name;
}

std::string PTOCodegen::TryGetSharedTileBufHandle(const std::shared_ptr<const ir::TileType>& tile_type,
                                                  const std::string& expected_type,
                                                  const ir::VarPtr& then_value,
                                                  const ir::VarPtr& else_value) const {
  if (emit_tile_addr_ || !fs_->tile.tile_storage_plan || !tile_type || !tile_type->memref_.has_value()) {
    return "";
  }
  auto memref = ir::GetDefinedMemRef(tile_type);
  const std::string ident = MemRefIdentityKey(memref);
  const auto& groups = fs_->tile.tile_storage_plan->identity_to_group;
  const auto it = groups.find(ident);
  if (it == groups.end()) return "";
  const auto& canonical = fs_->tile.storage_group_names[it->second];
  // A mixed-type identity must never re-type the shared SSA. A view also
  // requires exact common yield identity, rather than just shared storage.
  // Its definition must dominate this if: function-wide emitted-name dedup
  // contains allocations from completed sibling regions, which cannot be reused.
  // Before declaration, the pre-populated type may come from another alias.
  if (fs_->tile.tile_storage_plan->IsMixedTypeIdentity(ident) || fs_->tile.tile_view_scope.count(canonical)) {
    const auto memory_space = tile_type->GetMemorySpace();
    if (!memory_space.has_value()) return "";
    // InitMemRef may inherit only the then arm's storage. That does not prove
    // the else arm aliases it: reusing an independently live outer tile here
    // would let a re-pointed else producer overwrite that outer value.
    // A shared binding also cannot change address spaces across the merge.
    std::string shared_handle;
    for (const auto& value : {then_value, else_value}) {
      if (!value) return "";
      auto value_tile = As<ir::TileType>(value->GetType());
      if (!value_tile || value_tile->GetMemorySpace() != memory_space || !value_tile->memref_.has_value() ||
          MemRefIdentityKey(ir::GetDefinedMemRef(value_tile)) != ident) {
        return "";
      }
      auto source = fs_->core.var_to_mlir.find(GetVarKey(value));
      if (source == fs_->core.var_to_mlir.end()) return "";
      if (shared_handle.empty()) {
        shared_handle = source->second;
      } else if (shared_handle != source->second) {
        return "";
      }
    }
    // A previous merge may have rejected the identity's canonical sibling
    // allocation and bound its result to a new head handle. Follow the actual
    // common yield binding; the identity map can still name that rejected handle.
    if (!HasDominatingTileDescriptor(shared_handle) || GetSSATileBufType(shared_handle) != expected_type) {
      return "";
    }
    return shared_handle;
  }
  return canonical;
}

bool PTOCodegen::HasDominatingTileDescriptor(const std::string& name) const {
  const auto alloc_scope = fs_->tile.tile_alloc_scope.find(name);
  const auto view_scope = fs_->tile.tile_view_scope.find(name);
  return (alloc_scope != fs_->tile.tile_alloc_scope.end() &&
          fs_->tile.active_tile_alloc_scopes.count(alloc_scope->second)) ||
         (view_scope != fs_->tile.tile_view_scope.end() &&
          fs_->tile.active_tile_alloc_scopes.count(view_scope->second));
}

void PTOCodegen::DeclareTileBufAtHead(const std::string& ssa_name, const TileAllocSpec& spec,
                                      const ir::Span& span) {
  // Both arms may yield the same dominating view. Its SSA is already defined
  // by the view op; reuse it without staging a second alloc_tile or copying it.
  if (fs_->tile.tile_view_scope.count(ssa_name)) {
    INTERNAL_CHECK_SPAN(HasDominatingTileDescriptor(ssa_name), span)
        << "Internal error: shared view must dominate if";
    return;
  }
  if (!fs_->tile.emitted_tile_alloc_names.insert(ssa_name).second) {
    return;  // already declared — in the head, or inline earlier in the body
  }
  const auto fields = EmitAllocTileOperands(spec, &span);
  fs_->tile.extra_alloc_tiles.push_back(FunctionState::TileStorageState::ExtraAllocTile{
      ssa_name, fields.type_str, fields.addr_ssa, fields.valid_row_ssa, fields.valid_col_ssa});
  RegisterTileBufType(ssa_name, fields.type_str, fields.tile_type);
  RegisterMutableTileName(ssa_name);
  fs_->tile.tile_alloc_scope[ssa_name] = 0;
}

void PTOCodegen::SetCurrentResultBuf(const std::string& buf) { fs_->tile.current_result_buf = buf; }

void PTOCodegen::RegisterTileBufType(const std::string& ssa_name, const std::string& type_string,
                                     const std::shared_ptr<const ir::TileType>& tile_type) {
  fs_->tile.ssa_to_tile_buf_type[ssa_name] = type_string;
  if (tile_type) fs_->tile.ssa_to_tile_type[ssa_name] = tile_type;
}

std::string PTOCodegen::GetSSATileBufType(const std::string& ssa_name) const {
  auto it = fs_->tile.ssa_to_tile_buf_type.find(ssa_name);
  return it != fs_->tile.ssa_to_tile_buf_type.end() ? it->second : std::string{};
}

void PTOCodegen::RegisterTileViewName(const std::string& ssa_name, const std::string& reshape_source) {
  if (auto view = fs_->cross_core.c2v_views.find(reshape_source); view != fs_->cross_core.c2v_views.end()) {
    const auto target = fs_->tile.ssa_to_tile_type.find(ssa_name);
    if (target != fs_->tile.ssa_to_tile_type.end()) {
      const auto& layout = target->second->tile_view_;
      if (!layout ||
          (layout->blayout == ir::TileLayout::row_major && layout->slayout == ir::TileLayout::none_box &&
           layout->compact == ir::CompactMode::null)) {
        fs_->cross_core.c2v_views[ssa_name] = view->second;
      }
    }
  }
  // Fresh views define SSA descriptors but are not alloc_tile declarations.
  // Keep their dominance separate so allocation hoisting cannot redeclare a
  // view at the function head. Address-backed views keep their alloc scope.
  if (!fs_->tile.tile_alloc_scope.count(ssa_name)) {
    fs_->tile.tile_view_scope.try_emplace(ssa_name, fs_->tile.tile_alloc_scope_stack.back());
  }
  const auto source = fs_->tile.tile_view_names.find(reshape_source);
  fs_->tile.tile_view_names[ssa_name] = source != fs_->tile.tile_view_names.end()
                                            ? source->second
                                            : (reshape_source.empty() ? ssa_name : reshape_source);
}

bool PTOCodegen::IsTileViewName(const std::string& ssa_name) const {
  return fs_->tile.tile_view_names.count(ssa_name) > 0;
}

void PTOCodegen::RequireNZInsertSourceAlignment(const std::string& ssa_name, const ir::Span& span,
                                                int64_t column_block) {
  fs_->shape.nz_insert_sources.emplace(
      ssa_name, FunctionState::TileShapeCheckState::NZInsertAlignment{column_block, span});
}

void PTOCodegen::RequireNZInsertShape(const std::string& ssa_name, NZInsertShape requirement) {
  fs_->shape.scaled_insert_shapes.push_back({ssa_name, std::move(requirement), fs_->shape.shape_position});
}

void PTOCodegen::RecordTileValidShapeUpdate(const std::string& ssa_name, const ir::ExprPtr& rows,
                                            const ir::ExprPtr& cols) {
  RecordWindowEmptiness(fs_->shape.descriptor_update_emptiness, ssa_name, {rows, cols});
  RecordTileShapeDefinition(ssa_name, {rows, cols});
}

void PTOCodegen::RecordTileShapeDefinition(const std::string& descriptor, std::vector<ir::ExprPtr> shape) {
  fs_->shape.shape_nodes.push_back({descriptor, std::move(shape), {fs_->shape.shape_position}});
  fs_->shape.shape_position = fs_->shape.shape_nodes.size() - 1;
}

void PTOCodegen::RequireFixpipeMoveShape(const ir::ExprPtr& acc, const ir::Span& span) {
  fs_->shape.writeback_shapes.push_back({GetExprAsCode(acc),
                                         ir::GetValidShape(As<ir::TileType>(acc->GetType())), span,
                                         fs_->shape.shape_position});
}

std::vector<size_t> PTOCodegen::GetReachingTileShapeDefinitions(const std::string& descriptor,
                                                                size_t position,
                                                                bool* has_undefined_path) const {
  std::vector<size_t> definitions;
  std::vector<size_t> pending{position};
  std::unordered_set<size_t> visited;
  while (!pending.empty()) {
    const size_t current = pending.back();
    pending.pop_back();
    if (!visited.insert(current).second) continue;
    const auto& node = fs_->shape.shape_nodes[current];
    if (node.descriptor == descriptor) {
      // This definition supersedes earlier writes to the same descriptor on this path.
      definitions.push_back(current);
    } else {
      // The codegen-time query must also consider unfinished loop backedges.
      // A dominating update in this iteration stops the walk before the header.
      if (has_undefined_path &&
          (node.predecessors.empty() || fs_->shape.cube_shape_open_loop_headers.count(current))) {
        *has_undefined_path = true;
      }
      pending.insert(pending.end(), node.predecessors.begin(), node.predecessors.end());
    }
  }
  return definitions;
}

std::shared_ptr<const ir::TileType> PTOCodegen::GetStaticCubeOperandType(const ir::ExprPtr& operand) {
  auto tile = As<ir::TileType>(operand->GetType());
  if (!tile) return nullptr;
  const auto ref = tile->memref_.value_or(nullptr);
  const bool may_be_mutated = fs_->shape.has_unbound_validity_update ||
                              (ref && fs_->shape.cube_validity_mutated_bases.count(ref->base_.get()));
  auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile);
  if (may_be_mutated) {
    bool undefined = false;
    const auto definitions =
        GetReachingTileShapeDefinitions(GetExprAsCode(operand), fs_->shape.shape_position, &undefined);
    if (undefined || definitions.empty()) return nullptr;
    view.valid_shape = fs_->shape.shape_nodes[definitions.front()].shape;
    for (size_t pos : definitions) {
      if (!ir::tile_view_semantics::ShapeExprListsEquivalent(view.valid_shape,
                                                             fs_->shape.shape_nodes[pos].shape)) {
        return nullptr;
      }
    }
  }
  if (!std::all_of(view.valid_shape.begin(), view.valid_shape.end(),
                   [](const auto& extent) { return As<ir::ConstInt>(extent) != nullptr; })) {
    return nullptr;
  }
  if (!may_be_mutated) return tile;
  return std::make_shared<ir::TileType>(tile->shape_, tile->dtype_, tile->memref_, view, tile->memory_space_);
}

void PTOCodegen::ValidateFixpipeWritebackShapes() const {
  for (const auto& move : fs_->shape.writeback_shapes) {
    for (const size_t pos : GetReachingTileShapeDefinitions(move.descriptor, move.position)) {
      CHECK_SPAN(
          ir::tile_view_semantics::ShapeExprListsEquivalent(fs_->shape.shape_nodes[pos].shape, move.expected),
          move.span)
          << "FIXPIPE writeback requires the live Acc valid shape to match the source handle; "
             "pass the handle returned by tile.set_validshape";
    }
  }
}

void PTOCodegen::ValidateFixpipeInsertShapes() const {
  for (const auto& insert : fs_->shape.scaled_insert_shapes) {
    const auto& req = insert.requirement;
    for (const size_t pos : GetReachingTileShapeDefinitions(insert.descriptor, insert.position)) {
      const auto& shape = fs_->shape.shape_nodes[pos].shape;
      INTERNAL_CHECK_SPAN(shape.size() == 2, req.span) << "Internal error: expected rank-2 Acc shape";
      const auto width = As<ir::ConstInt>(shape[1]);
      CHECK_SPAN(width && width->value_ % req.column_block == 0, req.span)
          << "tile.assemble: NZ insertion requires the live Acc valid columns to be a compile-time multiple "
             "of "
          << req.column_block;
      CHECK_SPAN(ir::AreExprsEqual(shape[0], req.physical_rows), req.span)
          << "tile.assemble with pre_quant requires the live shape to preserve the physical Acc rows";
      CHECK_SPAN(width->value_ <= req.verified_width, req.span)
          << "tile.assemble with pre_quant requires the live Acc width to fit the verified insertion window";
      CHECK_SPAN(!req.requires_full_width || width->value_ == req.verified_width, req.span)
          << "tile.assemble with pre_quant requires a full-width Acc when the Mat target is not reused";
    }
  }
}

void PTOCodegen::RegisterMutableTileName(const std::string& ssa_name) {
  fs_->tile.mutable_tile_names.insert(ssa_name);
}

bool PTOCodegen::IsMutableTileName(const std::string& ssa_name) const {
  return fs_->tile.mutable_tile_names.count(ssa_name) > 0;
}

std::optional<bool> PTOCodegen::GetStaticTileWindowEmptiness(
    const std::string& descriptor, DataType dtype, const std::vector<ir::ExprPtr>& valid_shape) const {
  const auto empty = StaticWindowEmptiness(valid_shape);
  const auto may_change = [&](const auto& updates, const auto& key) {
    const auto update = updates.find(key);
    return update != updates.end() && update->second != empty;
  };
  if (may_change(fs_->shape.descriptor_update_emptiness, descriptor) ||
      (fs_->shape.inside_repeating_shape_loop && fs_->tile.tile_storage_plan &&
       may_change(fs_->tile.tile_storage_plan->valid_shape_update_emptiness, dtype.Code()))) {
    return std::nullopt;
  }
  return empty;
}

void PTOCodegen::RegisterTpopTileName(const std::string& ssa_name, int c2v_pipe) {
  fs_->tile.tpop_tile_names.insert(ssa_name);
  auto type = fs_->tile.ssa_to_tile_type.find(ssa_name);
  if (c2v_pipe >= 0 && separate_vf_ && type != fs_->tile.ssa_to_tile_type.end()) {
    const auto layout = ir::tile_view_semantics::GetEffectiveTileView(*type->second);
    if (layout.blayout == ir::TileLayout::row_major && layout.slayout == ir::TileLayout::none_box &&
        layout.compact == ir::CompactMode::null) {
      fs_->cross_core.c2v_views[ssa_name] = {ssa_name, c2v_pipe, 0};
    }
  }
}

void PTOCodegen::RecordExplicitPipeFlag() { fs_->tile.has_explicit_pipe_flags = true; }

void PTOCodegen::RecordManualBufferToken() { fs_->tile.has_manual_buffer_tokens = true; }

void PTOCodegen::RecordVecReservation(const std::string& handle, int base, int size) {
  fs_->cross_core.vec_reservations[handle] = {base, static_cast<int64_t>(base) + size};
}

void PTOCodegen::RecordC2VByteQuantPipe(int pipe_id) { fs_->cross_core.c2v_byte_quant_pipes.insert(pipe_id); }

bool PTOCodegen::IsC2VByteQuantPipe(int pipe_id) const {
  return fs_->cross_core.c2v_byte_quant_pipes.count(pipe_id);
}

void PTOCodegen::RecordC2VPipeDtype(int pipe_id, DataType dtype) {
  fs_->cross_core.c2v_payload_dtypes.insert_or_assign(pipe_id, dtype);
}

std::optional<DataType> PTOCodegen::GetC2VPipeDtype(int pipe_id) const {
  auto found = fs_->cross_core.c2v_payload_dtypes.find(pipe_id);
  if (found == fs_->cross_core.c2v_payload_dtypes.end()) {
    return std::nullopt;
  }
  return found->second;
}

void PTOCodegen::RecordC2VBuffer(int pipe, const std::string& handle, int slot_size, int slot_count) {
  const auto it = fs_->cross_core.vec_reservations.find(handle);
  if (it != fs_->cross_core.vec_reservations.end() && slot_count > 0 &&
      static_cast<int64_t>(slot_size) * slot_count <= it->second.second - it->second.first) {
    fs_->cross_core.c2v_buffers[pipe] = {it->second, slot_size};
  } else {
    fs_->cross_core.c2v_buffers.erase(pipe);
  }
}

bool PTOCodegen::IsLocallyBoundTileName(const std::string& ssa_name) const {
  const auto source = fs_->tile.tile_view_names.find(ssa_name);
  const auto& root = source == fs_->tile.tile_view_names.end() ? ssa_name : source->second;
  return IsMutableTileName(root) || fs_->tile.tpop_tile_names.count(root) > 0 ||
         fs_->tile.locally_bound_subview_names.count(root) > 0;
}

void PTOCodegen::EmitCubeGuard(const std::string& predicate, const std::string& reason) {
  // PTOAS lowers pto.assert to PTO-ISA DEBUG_CHECK, which depends on a
  // device printf implementation. The CPU simulator and device compiler
  // provide different trap intrinsics and both must enforce this guard.
  EmitStructural("emitc.if " + predicate + " {");
  EmitStructural("} else {");
  IncreaseIndent();
  Emit("emitc.verbatim \"// " + reason +
       R"(\0A#if defined(__CPU_SIM)\0A__builtin_trap();\0A#else\0Atrap();\0A#endif")");
  DecreaseIndent();
  EmitStructural("}");
}

void PTOCodegen::CheckCubeInstruction(const ir::CallPtr& op, size_t lhs, size_t rhs, MxMode mx_mode) {
  const bool mx = mx_mode != MxMode::kNone;
  auto require_alignment = [&](const std::string& addr, int64_t alignment) {
    const auto rem = NewTemp(), ok = NewTemp();
    Emit(rem + " = arith.remui " + addr + ", " + GetOrEmitConstant(alignment, DataType::INT64) + " : i64");
    Emit(ok + " = arith.cmpi eq, " + rem + ", " + GetOrEmitConstant(int64_t{0}, DataType::INT64) + " : i64");
    EmitCubeGuard(ok, "unaligned Cube operand address");
  };
  auto check_address = [&](const ir::TypePtr& type, const std::string& ssa, int64_t alignment) {
    const auto tile = As<ir::TileType>(type);
    const auto buffer = As<ir::BufferType>(type);
    const auto space = tile ? tile->GetMemorySpace() : std::optional<ir::MemorySpace>(buffer->memory_space_);
    if (!space) return;
    const auto* subview = FindSubviewAncestor(ssa);
    if (tile && !subview) {
      // Cube operands are local: only Vec tiles can be caller-owned and FIFO
      // handles live in Mat or Vec. PTOAS aligns fresh allocations. For addressed
      // tiles, AllocateMemoryAddr has folded the base and declared slot displacement.
      if (!emit_tile_addr_ || !tile->memref_.value_or(nullptr)) return;
      const auto& offset = ir::GetDefinedMemRef(tile)->byte_offset_;
      if (auto fixed = ir::GetConstantDimension(offset)) {
        CHECK_SPAN(*fixed >= 0 && *fixed % alignment == 0, op->span_)
            << op->op_->name_ << " requires a " << alignment << "-byte aligned "
            << ir::MemorySpaceToString(*space) << " address, got " << *fixed;
      } else {
        require_alignment(EmitCastToI64(offset, GetExprAsCode(offset)), alignment);
      }
      return;
    }
    if (*space == ir::MemorySpace::Bias) {
      // Bias is one contiguous row. PTO-ISA exposes its address as an integer,
      // so use the original base and column displacements for a sliced row.
      auto addr = GetOrEmitConstant(int64_t{0}, DataType::INT64);
      const auto bytes = GetOrEmitConstant(static_cast<int64_t>(tile->dtype_.GetByte()), DataType::INT64);
      std::string root = ssa;
      while (const auto* view = FindSubviewAncestor(root)) {
        const auto col = EmitCastToI64(view->col_offset, GetExprAsCode(view->col_offset));
        const auto displacement = NewTemp(), next = NewTemp();
        Emit(displacement + " = arith.muli " + col + ", " + bytes + " : i64");
        Emit(next + " = arith.addi " + addr + ", " + displacement + " : i64");
        addr = next;
        root = view->source_ssa;
      }
      auto it = fs_->tile.ssa_to_tile_type.find(root);
      if (emit_tile_addr_ && it != fs_->tile.ssa_to_tile_type.end() &&
          it->second->memref_.value_or(nullptr)) {
        const auto base = ir::GetDefinedMemRef(it->second)->byte_offset_;
        const auto sum = NewTemp();
        Emit(sum + " = arith.addi " + addr + ", " + EmitCastToI64(base, GetExprAsCode(base)) + " : i64");
        addr = sum;
      }
      require_alignment(addr, alignment);
      return;
    }
    // A boxed subview's logical MemRef offset is not its physical byte offset.
    // Buffer IR likewise exposes the final descriptor (including slot selection).
    const std::string ptr_type = "!pto.ptr<" + GetTypeString(tile ? tile->dtype_ : buffer->dtype_) + ", " +
                                 MemorySpaceToMLIR(*space) + ">";
    const auto ptr = NewTemp(), addr = NewTemp();
    Emit(ptr + " = pto.tile_buf_addr " + ssa + " : " + GetSSATileBufType(ssa) + " -> " + ptr_type);
    Emit(addr + " = pto.castptr " + ptr + " : " + ptr_type + " -> i64");
    // The simulator backs each L0 region with host storage. Its malloc address
    // need not have the alignment of byte offset zero in the device region.
    const auto offset = NewTemp();
    Emit(R"(emitc.verbatim "#if defined(__CPU_SIM)\0A#define PYPTO_CUBE_BYTE_ADDRESS(a) )"
         R"(pto::NPUMemoryModel::Instance().GetNPUAddr(reinterpret_cast<char *>(a))\0A#else)"
         R"(\0A#define PYPTO_CUBE_BYTE_ADDRESS(a) (a)\0A#endif")");
    Emit(offset + " = emitc.call_opaque \"PYPTO_CUBE_BYTE_ADDRESS\"(" + addr + ") : (i64) -> i64");
    Emit(R"(emitc.verbatim "#undef PYPTO_CUBE_BYTE_ADDRESS")");
    require_alignment(offset, alignment);
  };
  for (const size_t i : {lhs, rhs}) {
    const auto& arg = op->args_[i];
    const auto tile = As<ir::TileType>(arg->GetType());
    const int64_t alignment = mx && tile && ir::IsMxFp8DataType(tile->dtype_)
                                  ? int64_t{ir::kMxFp8OperandAlignment}
                                  : int64_t{ir::kCubeOperandAlignment};
    check_address(arg->GetType(), GetExprAsCode(arg), alignment);
  }
  if (auto result = GetCurrentResultTileType()) {
    check_address(result, GetCurrentResultTarget(), ir::kCubeAccAlignment);
  }
  const auto& last = op->args_.back();
  if (As<ir::BufferType>(last->GetType())) {
    check_address(last->GetType(), GetExprAsCode(last), ir::kCubeAccAlignment);
  }
  // Fetch symbolic extents from the live descriptor, in logical elements even for FP4.
  // Buffer IR represents a dynamic dimension by -1; Tile IR carries an expression.
  struct Extent {
    std::optional<int64_t> value;
    std::string ssa;
  };
  std::map<size_t, std::pair<std::string, std::string>> live_shapes;
  auto live_dimension = [&](size_t index, size_t axis) {
    auto [it, fresh] = live_shapes.try_emplace(index);
    if (fresh) {
      const auto& operand = op->args_[index];
      it->second = {NewTemp(), NewTemp()};
      Emit(it->second.first + ", " + it->second.second + " = pto.get_validshape " + GetExprAsCode(operand) +
           " : " + GetExprTypeAnnotation(operand));
    }
    return axis == 0 ? it->second.first : it->second.second;
  };
  const auto lhs_type = GetStaticCubeOperandType(op->args_[lhs]);
  const auto rhs_type = GetStaticCubeOperandType(op->args_[rhs]);
  auto extent = [&](size_t index, size_t axis) -> Extent {
    const auto& arg = op->args_[index];
    std::optional<int64_t> value;
    if (ir::IsA<ir::TileType>(arg->GetType())) {
      const auto& tile = index == lhs ? lhs_type : rhs_type;
      if (tile) {
        value = ir::GetConstantDimension(ir::GetMatmulLogicalShape(tile, true)[axis]);
      }
    } else {
      const auto buffer = As<ir::BufferType>(arg->GetType());
      INTERNAL_CHECK(buffer) << "Internal error: matrix instruction operand must be a tile or buffer";
      if (buffer->valid_shape_[axis] >= 0) value = buffer->valid_shape_[axis];
    }
    const auto dim = value ? std::string{} : live_dimension(index, axis);
    const bool mx_k = mx && ((index == lhs && axis == 1) || (index == rhs && axis == 0));
    if (mx_k && mx_mode == MxMode::kGemm) {
      // Physical and valid GEMM K are both multiples of 64, so their counts
      // of 32-element scale groups agree exactly when K agrees. GEMV may pad K.
      const auto physical = ir::GetMatmulLogicalShape(As<ir::TileType>(arg->GetType()))[axis];
      const auto fixed = ir::GetConstantDimension(physical);
      if (fixed && value) {
        CHECK_SPAN(*fixed == *value, op->span_)
            << op->op_->name_ << " requires matching physical and valid K for MX scale groups";
      } else {
        const auto physical_k = fixed ? GetOrEmitConstant(*fixed, DataType::INDEX)
                                      : EmitCastToIndex(physical, GetExprAsCode(physical));
        const auto valid_k = value ? GetOrEmitConstant(*value, DataType::INDEX) : dim;
        const auto ok = NewTemp();
        Emit(ok + " = arith.cmpi eq, " + physical_k + ", " + valid_k + " : index");
        EmitCubeGuard(ok, "MAD_MX requires matching physical and valid K for MX scale groups");
        // Once equal, a known physical K also determines the live extent.
        if (fixed) value = fixed;
      }
    }
    if (value) {
      // An extent can become constant after type inference during loop specialization.
      CHECK_SPAN(*value > 0 && *value <= 4095, op->span_)
          << op->op_->name_ << " requires instruction valid M, K and N between 1 and 4095, got " << *value;
      if (mx_k) {
        CHECK_SPAN(*value % 64 == 0, op->span_) << "MAD_MX valid K must be divisible by 64";
      }
      return {value, ""};
    }
    const auto lo = NewTemp(), hi = NewTemp(), ok = NewTemp();
    Emit(lo + " = arith.cmpi sgt, " + dim + ", " + GetOrEmitConstant(int64_t{0}, DataType::INDEX) +
         " : index");
    Emit(hi + " = arith.cmpi sle, " + dim + ", " + GetOrEmitConstant(int64_t{4095}, DataType::INDEX) +
         " : index");
    Emit(ok + " = arith.andi " + lo + ", " + hi + " : i1");
    EmitCubeGuard(ok, "MAD valid extent outside [1,4095]");
    return {std::nullopt, dim};
  };
  extent(lhs, 0);
  const auto n = extent(rhs, 1);
  const auto a = extent(lhs, 1), b = extent(rhs, 0);
  auto as_index = [&](const Extent& e) {
    return e.value ? GetOrEmitConstant(*e.value, DataType::INDEX) : e.ssa;
  };
  if (const auto bias = As<ir::TileType>(last->GetType());
      bias && bias->GetMemorySpace() == ir::MemorySpace::Bias) {
    check_address(bias, GetExprAsCode(last), ir::kCubeBiasAlignment);
    const auto known_bias = GetStaticCubeOperandType(last);
    const auto width = known_bias ? ir::GetConstantDimension(ir::GetValidShape(known_bias)[1]) : std::nullopt;
    if (n.value && width) {
      CHECK_SPAN(*width >= *n.value, op->span_) << op->op_->name_ << " bias row must cover MAD valid N";
    } else {
      const size_t bias_index = op->args_.size() - 1;
      const auto bias_width =
          width ? GetOrEmitConstant(*width, DataType::INDEX) : live_dimension(bias_index, 1);
      const auto ok = NewTemp();
      Emit(ok + " = arith.cmpi sge, " + bias_width + ", " + as_index(n) + " : index");
      EmitCubeGuard(ok, "bias row must cover MAD valid N");
    }
  }
  if (!a.value || !b.value) {
    auto equal = NewTemp();
    Emit(equal + " = arith.cmpi eq, " + as_index(a) + ", " + as_index(b) + " : index");
    EmitCubeGuard(equal, "MAD operands require matching valid K");
  } else {
    CHECK_SPAN(*a.value == *b.value, op->span_) << op->op_->name_ << " requires matching valid K";
  }
  if (mx && (!a.value || !b.value)) {
    auto rem = NewTemp(), aligned = NewTemp();
    Emit(rem + " = arith.remui " + (a.value ? b.ssa : a.ssa) + ", " +
         GetOrEmitConstant(int64_t{64}, DataType::INDEX) + " : index");
    Emit(aligned + " = arith.cmpi eq, " + rem + ", " + GetOrEmitConstant(int64_t{0}, DataType::INDEX) +
         " : index");
    EmitCubeGuard(aligned, "MAD_MX valid K must be divisible by 64");
  }
}

std::string PTOCodegen::EnsureTileView(
    const std::string& source, const std::string& source_type,
    const std::shared_ptr<const ir::TileType>& tile_type, const std::string& name_hint,
    std::optional<std::pair<std::string, std::string>> mutable_valid_shape) {
  const std::string view_type = mutable_valid_shape ? GetTileBufTypeStringFromTileType(tile_type)
                                                    : GetViewTileBufTypeStringFromTileType(tile_type);
  // Equal dynamic types can still have independent live validity. Never reuse
  // the source when initializing a mutable alias (e.g. fillpad's output).
  if (!mutable_valid_shape && source_type == view_type) return source;
  const std::string view = NewNamedTemp(name_hint);
  RegisterTileBufType(view, view_type, tile_type);
  RegisterTileViewName(view, source);
  Emit(view + " = pto.treshape " + source +
       (source_type.empty() ? "" : " : " + source_type + " -> " + view_type));
  if (mutable_valid_shape) {
    // TRESHAPE copies the address only; initialize the fresh handle's dynamic
    // valid extents without mutating the source's metadata.
    RegisterMutableTileName(view);
    Emit("pto.set_validshape " + view + ", " + mutable_valid_shape->first + ", " +
         mutable_valid_shape->second + " : " + view_type);
  }
  return view;
}

PTOCodegen::TupleOutput PTOCodegen::PrepareTileDestination(const ir::VarPtr& var, const std::string& storage,
                                                           const std::string& op_name) {
  const auto tile_type = ir::As<ir::TileType>(var->GetType());
  INTERNAL_CHECK_SPAN(tile_type, var->span_) << "Internal error: tile destination requires a TileType";
  TupleOutput output{storage, GetSSATileBufType(storage), var, tile_type};
  if (emit_tile_addr_) return output;

  const auto actual = fs_->tile.ssa_to_tile_type.find(storage);
  INTERNAL_CHECK_SPAN(actual != fs_->tile.ssa_to_tile_type.end(), var->span_)
      << "Internal error: missing physical type for tile destination " << storage;
  const auto src = ExtractTileTypeInfo(*actual->second, GetTypeString(actual->second->dtype_));
  const auto dst = ExtractTileTypeInfo(*tile_type, GetTypeString(tile_type->dtype_));
  const bool same_space = actual->second->GetMemorySpace() == tile_type->GetMemorySpace();
  // An alloc carries runtime valid operands while a view can have static valid
  // dimensions. Padding is produced by fillpad itself. Neither difference means
  // that a correctly shaped destination needs another reinterpretation.
  if (same_space && src.dtype_str == dst.dtype_str && src.rows == dst.rows && src.cols == dst.cols &&
      src.blayout == dst.blayout && src.slayout == dst.slayout && src.fractal == dst.fractal &&
      src.compact == dst.compact) {
    return output;
  }

  // Packed FP4 can reuse an identical descriptor, but PTOAS cannot treshape
  // to or from the packed dtype. Address-backed aliases returned above.
  CHECK_SPAN(!actual->second->dtype_.IsPackedFp4() && !tile_type->dtype_.IsPackedFp4(), var->span_)
      << op_name << ": FP4E2M1X2 tile aliases require PYPTO or DSA_RP addressed memory; "
      << "PTOAS does not support packed-FP4 tile treshape";

  // Mirror the storage constraints of PTOAS treshape.
  const __int128 src_bits = static_cast<__int128>(src.rows) * src.cols * actual->second->dtype_.GetBit();
  const __int128 dst_bits = static_cast<__int128>(dst.rows) * dst.cols * tile_type->dtype_.GetBit();
  const bool src_boxed = src.slayout != ir::TileLayout::none_box;
  const bool dst_boxed = dst.slayout != ir::TileLayout::none_box;
  CHECK_SPAN(same_space && src_bits == dst_bits && src_boxed == dst_boxed, var->span_)
      << op_name << " in PTOAS codegen cannot reinterpret shared destination storage from " << output.type_str
      << " to " << GetTileBufTypeStringFromTileType(tile_type);
  const auto view = ir::tile_view_semantics::GetEffectiveTileView(*tile_type);
  CHECK_SPAN(!view.valid_shape.empty() &&
                 std::all_of(view.valid_shape.begin(), view.valid_shape.end(),
                             [](const ir::ExprPtr& dim) { return ir::As<ir::ConstInt>(dim) != nullptr; }),
             var->span_)
      << op_name
      << " in PTOAS codegen requires compile-time static valid_shape on the destination "
         "when reinterpreting a shared buffer";
  // Emit in the current region and bind only this result at its definition.
  // A global storage->view cache could leak a branch-local SSA into a sibling
  // branch or the continuation. The canonical storage binding stays unchanged.
  output.name = EnsureTileView(storage, output.type_str, tile_type, "dst_view");
  output.type_str = GetSSATileBufType(output.name);
  return output;
}

void PTOCodegen::RegisterSubviewMaterialization(const std::string& subview_ssa,
                                                const SubviewMaterializationInfo& info) {
  fs_->tile.subview_materializations[subview_ssa] = info;
  // Definitions precede uses, so cache contiguous ancestry as each subview is
  // emitted. Cropping columns across multiple rows retains the parent's pitch;
  // reshaping that descriptor to the packed window size is illegal in PTOAS.
  // Requiring the parent to be eligible keeps a later full-width child from
  // hiding a strided ancestor, without repeatedly walking the chain or merging
  // distinct offsets in tile_view_names (which would break alias checks).
  const bool contiguous = info.view_rows == 1 || (info.source_cols > 0 && info.view_cols == info.source_cols);
  // A flattened VF address can describe dense windows with a known start.
  // Preserve the receive itself so aliases use the same symbolic VMI pointer.
  auto parent = fs_->cross_core.c2v_views.find(info.source_ssa);
  if (contiguous && parent != fs_->cross_core.c2v_views.end() && info.source_cols > 0) {
    const auto row = As<ir::ConstInt>(info.row_offset);
    const auto col = As<ir::ConstInt>(info.col_offset);
    int64_t elements;
    if (row && col && row->value_ >= 0 && col->value_ >= 0 &&
        !__builtin_mul_overflow(row->value_, info.source_cols, &elements) &&
        !__builtin_add_overflow(elements, col->value_, &elements)) {
      const auto& type = fs_->tile.ssa_to_tile_type.at(info.source_ssa);
      auto bytes = ir::storage_size::StaticLogicalOffsetToByte(elements, type->dtype_);
      if (bytes &&
          *bytes <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max() - parent->second.byte_offset)) {
        fs_->cross_core.c2v_views[subview_ssa] = {parent->second.received, parent->second.pipe,
                                                  parent->second.byte_offset + static_cast<int64_t>(*bytes)};
      }
    }
  }
  if (contiguous && IsLocallyBoundTileName(info.source_ssa)) {
    fs_->tile.locally_bound_subview_names.insert(subview_ssa);
  } else {
    fs_->tile.locally_bound_subview_names.erase(subview_ssa);
  }
}

PTOCodegen::SubviewMaterializationInfo* PTOCodegen::GetSubviewMaterialization(
    const std::string& subview_ssa) {
  auto it = fs_->tile.subview_materializations.find(subview_ssa);
  return it != fs_->tile.subview_materializations.end() ? &it->second : nullptr;
}

const PTOCodegen::SubviewMaterializationInfo* PTOCodegen::GetSubviewMaterialization(
    const std::string& subview_ssa) const {
  auto it = fs_->tile.subview_materializations.find(subview_ssa);
  return it != fs_->tile.subview_materializations.end() ? &it->second : nullptr;
}

const PTOCodegen::SubviewMaterializationInfo* PTOCodegen::FindSubviewAncestor(
    const std::string& ssa_name) const {
  if (const auto* view = GetSubviewMaterialization(ssa_name)) return view;
  // RegisterTileViewName tracks the original SSA through zero-copy reshape
  // chains, including fixed-address reshapes whose own alloc_tile is emitted.
  // Keep the regular materialization lookup exact; consumers that need the
  // ancestor's pitch must opt in to following this alias.
  const auto origin = fs_->tile.tile_view_names.find(ssa_name);
  return origin == fs_->tile.tile_view_names.end() ? nullptr : GetSubviewMaterialization(origin->second);
}

bool PTOCodegen::HasPhysicalSubviewBacking(const std::string& ssa_name) const {
  if (FindSubviewAncestor(ssa_name) || fs_->tile.subview_ssas.count(ssa_name)) return true;
  const auto origin = fs_->tile.tile_view_names.find(ssa_name);
  return origin != fs_->tile.tile_view_names.end() && fs_->tile.subview_ssas.count(origin->second) > 0;
}

void PTOCodegen::RecordGMSlotBufferSSA(const std::string& ssa, const DataType& dtype) {
  CHECK(dtype == DataType::FP32) << "__gm_pipe_buffer must use FP32 elements, got " << dtype.ToString();
  fs_->cross_core.gm_slot_buffer_ssa = ssa;
  fs_->cross_core.gm_slot_buffer_dtype = dtype;
}

std::string PTOCodegen::GetGMSlotBufferSSA() const { return fs_->cross_core.gm_slot_buffer_ssa; }

std::string PTOCodegen::GetSdmaWorkspaceArgSSA() const { return fs_->abi.sdma_workspace_arg_ssa; }

std::string PTOCodegen::GetL2CacheOffsetArgSSA() const { return fs_->abi.l2_cache_offset_arg; }

std::string PTOCodegen::GetDeferredCompletionRawArgsSSA() const {
  return fs_->abi.deferred_completion_raw_args_ssa;
}

std::string PTOCodegen::GetSpmdBlockIdxArgSSA() const { return fs_->abi.spmd_block_idx_arg; }

std::string PTOCodegen::GetSpmdBlockNumArgSSA() const { return fs_->abi.spmd_block_num_arg; }

std::string PTOCodegen::GetSpmdSubblockIdxArgSSA() const { return fs_->abi.spmd_subblock_idx_arg; }

std::string PTOCodegen::GetCommCtxSSAFor(const ir::Var* dist_var) const {
  if (dist_var == nullptr) return "";
  auto it = fs_->abi.dist_tensor_to_ctx.find(dist_var);
  if (it != fs_->abi.dist_tensor_to_ctx.end()) return it->second;
  if (auto iter_arg = dynamic_cast<const ir::IterArg*>(dist_var)) {
    if (auto init_var = AsVarLike(iter_arg->initValue_)) return GetCommCtxSSAFor(init_var.get());
  }
  return "";
}

void PTOCodegen::RegisterCommCtxFor(const ir::VarPtr& dist_var, const std::string& ctx_ssa) {
  if (!dist_var || ctx_ssa.empty()) return;
  fs_->abi.dist_tensor_to_ctx[GetVarKey(dist_var)] = ctx_ssa;
}

std::string PTOCodegen::GetGMSlotBufferSSAForPipe(int pipe_id, int dir_mask) {
  if (fs_->cross_core.gm_slot_buffer_ssa.empty()) {
    return "";
  }

  const auto key = std::make_pair(pipe_id, dir_mask);
  auto it = fs_->cross_core.gm_slot_buffer_region_by_pipe.find(key);
  if (it != fs_->cross_core.gm_slot_buffer_region_by_pipe.end()) {
    return it->second;
  }

  auto offset_it = gm_slot_buffer_offsets_.find(key);
  INTERNAL_CHECK(offset_it != gm_slot_buffer_offsets_.end())
      << "Internal error: missing GM slot buffer offset for frontend pipe id " << pipe_id << " and dir_mask "
      << dir_mask;
  const int64_t byte_offset = offset_it->second;

  std::string region_ssa = fs_->cross_core.gm_slot_buffer_ssa;
  if (byte_offset != 0) {
    const auto element_bytes = static_cast<int64_t>((fs_->cross_core.gm_slot_buffer_dtype.GetBit() + 7) / 8);
    CHECK(element_bytes > 0) << "Unsupported __gm_pipe_buffer dtype: "
                             << fs_->cross_core.gm_slot_buffer_dtype.ToString();
    CHECK(byte_offset % element_bytes == 0)
        << "GM slot buffer byte offset must be aligned to " << fs_->cross_core.gm_slot_buffer_dtype.ToString()
        << " elements, got " << byte_offset;
    const int64_t elem_offset = byte_offset / element_bytes;
    std::string offset_ssa = GetOrEmitConstant(elem_offset, DataType::INDEX);
    region_ssa = NewTemp();
    const std::string elem_type = GetTypeString(fs_->cross_core.gm_slot_buffer_dtype);
    Emit(region_ssa + " = pto.addptr " + fs_->cross_core.gm_slot_buffer_ssa + ", " + offset_ssa + " : <" +
         elem_type + ">, index -> <" + elem_type + ">");
  }

  fs_->cross_core.gm_slot_buffer_region_by_pipe[key] = region_ssa;
  return region_ssa;
}

bool PTOCodegen::IsAICFunction() const {
  return fs_->core.current_function && fs_->core.current_function->func_type_ == ir::FunctionType::AIC;
}

bool PTOCodegen::IsAIVFunction() const {
  return fs_->core.current_function && fs_->core.current_function->func_type_ == ir::FunctionType::AIV;
}

bool PTOCodegen::IsDualAivDispatchFunction() const {
  return fs_->core.current_function && fs_->core.current_function->HasAttr(ir::kAttrDualAivDispatch) &&
         fs_->core.current_function->GetAttr<bool>(ir::kAttrDualAivDispatch, false);
}

void PTOCodegen::EmitExtraAllocTiles() {
  // Regions first: every `pto.multi_tile_get` in the body reads one, so the
  // declaration has to dominate them all.
  EmitMultiBufferRegionAllocs();
  // These allocations are hoisted out of the body (e.g. reshape outputs), so no
  // single statement owns them; the function is the closest true source.
  SpanScope func_loc(this, fs_->core.current_function ? &fs_->core.current_function->span_ : nullptr);
  for (const auto& alloc : fs_->tile.extra_alloc_tiles) {
    std::ostringstream line;
    line << alloc.name << " = pto.alloc_tile";
    if (emit_tile_addr_ && !alloc.addr_ssa.empty()) {
      line << " addr = " << alloc.addr_ssa;
    }
    if (!alloc.valid_row_ssa.empty()) {
      line << " valid_row = " << alloc.valid_row_ssa;
    }
    if (!alloc.valid_col_ssa.empty()) {
      line << " valid_col = " << alloc.valid_col_ssa;
    }
    line << " : " << alloc.type_string;
    Emit(line.str());
  }
}

// ========================================================================
// Statement visitors
// ========================================================================

void PTOCodegen::VisitStmt(const ir::StmtPtr& stmt) {
  // Never reuse a scalar SSA defined inside a sibling/nested control-flow
  // region. Within each straight-line body all ring accesses share one index.
  const bool region_boundary = !As<ir::AssignStmt>(stmt) && !As<ir::EvalStmt>(stmt);
  if (region_boundary) fs_->multi_buffer.slot_index_ssa.clear();
  // Defensive: the first-class SplitAivScopeStmt region is consumed and erased
  // by LowerAutoVectorSplit (pass 23), well before codegen. There is no
  // ScopeStmt handler here, so a survivor would be silently unwrapped by the
  // base visitor — losing the region semantics. Fail loudly instead.
  INTERNAL_CHECK_SPAN(!ir::As<ir::SplitAivScopeStmt>(stmt), stmt->span_)
      << "Internal error: SplitAivScopeStmt reached PTO codegen; it must be lowered and erased by "
         "LowerAutoVectorSplit (pass 23).";
  // Primary location source: every op lowered under this statement is attributed
  // to the statement's source line unless a nested Call refines it (see
  // VisitExpr_(CallPtr)). The statement span is what passes reliably preserve —
  // they frequently rebuild the Call underneath it with a coarser span.
  SpanScope stmt_loc(this, &stmt->span_);
  if (const auto for_loop = As<ir::ForStmt>(stmt); for_loop || As<ir::WhileStmt>(stmt)) {
    const auto trip_count = for_loop ? ir::transform_utils::EvalConstTripCount(for_loop) : std::nullopt;
    const size_t entry = fs_->shape.shape_position;
    const size_t header = fs_->shape.shape_nodes.size();
    const size_t first_writeback = fs_->shape.writeback_shapes.size();
    const size_t first_insert = fs_->shape.scaled_insert_shapes.size();
    fs_->shape.shape_nodes.push_back({{}, {}, {entry}});
    fs_->shape.shape_position = header;
    const bool outer_repeating = fs_->shape.inside_repeating_shape_loop;
    fs_->shape.inside_repeating_shape_loop = outer_repeating || !trip_count || *trip_count > 1;
    fs_->shape.cube_shape_open_loop_headers.insert(header);
    ir::IRVisitor::VisitStmt(stmt);
    fs_->shape.cube_shape_open_loop_headers.erase(header);
    fs_->shape.inside_repeating_shape_loop = outer_repeating;
    if (trip_count == 0) {
      fs_->shape.shape_position = entry;
      while (fs_->shape.writeback_shapes.size() > first_writeback) fs_->shape.writeback_shapes.pop_back();
      while (fs_->shape.scaled_insert_shapes.size() > first_insert) {
        fs_->shape.scaled_insert_shapes.pop_back();
      }
    } else {
      if ((!trip_count || *trip_count > 1) && fs_->shape.shape_position != header) {
        fs_->shape.shape_nodes[header].predecessors.push_back(fs_->shape.shape_position);
      }
      // A dynamic loop can exit without executing the body.
      if (!trip_count) fs_->shape.shape_position = header;
    }
  } else {
    ir::IRVisitor::VisitStmt(stmt);
  }
  if (region_boundary) fs_->multi_buffer.slot_index_ssa.clear();
}

void PTOCodegen::VisitStmt_(const AssignStmtPtr& op) {
  if (inside_reg_scope_) {
    if (auto rhs = AsVarLike(op->value_); rhs && As<ir::TupleType>(op->var_->GetType())) {
      auto it = reg_tuple_values_.find(rhs.get());
      if (it != reg_tuple_values_.end()) {
        reg_tuple_values_[op->var_.get()] = it->second;
        return;
      }
    }
    if ((ir::IsVecRegType(op->var_->GetType()) || ir::IsMaskRegType(op->var_->GetType())) &&
        As<ir::TupleGetItemExpr>(op->value_)) {
      BindVarToMlir(op->var_, GetExprAsCode(op->value_));
      return;
    }
  }
  auto call = As<ir::Call>(op->value_);
  if (ir::IsOp(call, "tensor.dim")) {
    BindVarToMlir(op->var_, GetExprAsCode(call));
    return;
  }
  if (TryEmitVFCall(call, op->var_)) return;
  auto rhs_var = AsVarLike(op->value_);
  if (rhs_var && As<ir::TupleType>(op->var_->GetType())) {
    auto it = fs_->tile.tuple_result_aliases.find(rhs_var.get());
    if (it != fs_->tile.tuple_result_aliases.end()) {
      fs_->tile.tuple_result_aliases[op->var_.get()] = it->second;
      // A tuple can also carry a native SSA result alongside its borrowed fields.
      auto ssa = fs_->core.var_to_mlir.find(rhs_var.get());
      if (ssa != fs_->core.var_to_mlir.end()) BindVarToMlir(op->var_, ssa->second);
      return;
    }
  }
  if (auto item = ir::As<ir::TupleGetItemExpr>(op->value_)) {
    auto it = fs_->tile.tuple_result_aliases.find(AsVarLike(item->tuple_).get());
    if (it != fs_->tile.tuple_result_aliases.end()) {
      const auto& fields = it->second;
      INTERNAL_CHECK_SPAN(item->index_ >= 0 && static_cast<size_t>(item->index_) < fields.size(), op->span_)
          << "Internal error: tuple result projection out of bounds";
      if (const auto& operand = fields[item->index_]) {
        if (!ir::AsTensorTypeLike(op->var_->GetType())) {
          BindVarToMlir(op->var_, GetExprAsCode(operand));
          return;
        }
        // Reuse the tensor alias path below for the view, GM pointer and communication context.
        rhs_var = AsVarLike(operand);
      }
    }
  }
  if (TryEmitRegCall(call, op->var_)) return;
  if (fs_->core.buffer_ir && TryEmitBufferCall(call, op->var_)) return;
  const bool is_set_validshape = ir::IsOp(call, "tile.set_validshape");
  const auto* entry =
      fs_->tile.tile_storage_plan ? fs_->tile.tile_storage_plan->FindTileVarAlloc(op->var_.get()) : nullptr;
  const bool alias_result_to_in_place_input = entry && entry->aliases_in_place_input;
  const bool alias_array_update_to_input = ShouldAliasArrayUpdateResultToInput(op);
  const auto multi_tile_alias = FindMultiTileInputAlias(op);
  if (multi_tile_alias) {
    // Preserve the storage identity of an in-place read/write by reusing the
    // dominating operand handle for the same slot and physical window.
    const auto source = GetVarName(multi_tile_alias);
    const auto source_type = GetTileBufTypeStringFromTileType(As<TileType>(multi_tile_alias->GetType()));
    const auto target_type = GetTileBufTypeStringFromTileType(As<TileType>(op->var_->GetType()));
    if (source_type == target_type) {
      BindVarToMlir(op->var_, source);
    } else {
      const auto target = NewNamedTemp(op->var_->name_hint_ + "_slot_view");
      Emit(target + " = pto.treshape " + source + " : " + source_type + " -> " + target_type);
      BindVarToMlir(op->var_, target);
      fs_->tile.ssa_to_tile_buf_type[target] = target_type;
    }
  }

  if (ir::IsOp(call, "pld.tile.remote_load")) {
    auto result_tile_type = As<ir::TileType>(op->var_->GetType());
    INTERNAL_CHECK_SPAN(result_tile_type, call->span_)
        << "Internal error: pld.tile.remote_load result must be a TileType";
    const auto result_tile_view = ir::tile_view_semantics::GetEffectiveTileView(*result_tile_type);
    CheckExprVarsBound(result_tile_view.valid_shape, call->span_,
                       "pld.tile.remote_load inferred valid_shape");
  }

  if (auto tile_type = ir::GetTileTypeWithMemRef(op->var_->GetType())) {
    if (!is_set_validshape && !alias_result_to_in_place_input && !multi_tile_alias) {
      EmitAllocTileForVar(op->var_, tile_type);
    }
  }

  if (call) {
    if (backend_ != nullptr && backend_->GetOpInfo(call->op_->name_) != nullptr) {
      auto aliases = ir::TupleResultAliasOperands(call);
      if (!aliases.empty()) fs_->tile.tuple_result_aliases[op->var_.get()] = std::move(aliases);
      std::string result_buf =
          op->var_->name_hint_;  // Seed for readable MLIR names when no tile buffer exists.
      std::shared_ptr<const TileType> result_tile_type;
      if (auto tile_type = ir::GetTileTypeWithMemRef(op->var_->GetType())) {
        if (alias_result_to_in_place_input) {
          result_buf = GetExprAsCode(call->args_[0]);
          INTERNAL_CHECK(!result_buf.empty())
              << "Internal error: " << call->op_->name_ << " result must alias the input tile SSA";
          BindVarToMlir(op->var_, result_buf);
        } else {
          // Prefer per-var SSA name from fs_->core.var_to_mlir (set during per-var alloc binding)
          auto var_it = fs_->core.var_to_mlir.find(GetVarKey(op->var_));
          if (var_it != fs_->core.var_to_mlir.end()) {
            result_buf = var_it->second;
          } else {
            result_buf = GetTileBufForMemRef(ir::GetDefinedMemRef(tile_type));
          }
        }
        result_tile_type = tile_type;
      } else if (auto tile_type = As<TileType>(op->var_->GetType())) {
        // A MemRef-less tile result (e.g. a cross-core tpop result, whose data
        // lives in the reserved C2V/V2C slot) still needs a %-SSA name bound so
        // consumers resolve it; its tile_buf type comes from the TileType since
        // there is no MemRef to read. Register it before the op codegen runs so
        // GetCurrentResultTileBufTypeString() can emit the `-> type` annotation.
        result_tile_type = tile_type;
        const auto writeback = ir::op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
        // A MemRef-less AIV assemble writes through its borrowed Mat or FIFO target.
        if (IsAIVFunction() && ir::IsOp(call, "tile.assemble")) {
          const auto target = GetExprAsCode(call->args_[0]);
          const auto target_type = GetSSATileBufType(target);
          result_buf = target_type == GetTileBufTypeStringFromTileType(tile_type)
                           ? target
                           : EnsureTileView(target, target_type, tile_type, "writeback_view");
        } else if (writeback && As<TileType>(call->args_[*writeback]->GetType())) {
          // The result still borrows the input slot. Define a typed alias of
          // that handle before the DPS emitter writes it; a fresh SSA name
          // alone would leave its destination undefined. A view preserves
          // result metadata such as fillpad's padding and full valid extent.
          const auto source = GetExprAsCode(call->args_[*writeback]);
          result_buf = EnsureTileView(source, GetSSATileBufType(source), tile_type, "writeback_view");
        } else {
          result_buf = NewNamedTemp(op->var_->name_hint_);
          std::string type_str = GetTileBufTypeStringFromTileType(tile_type);
          if (!type_str.empty()) RegisterTileBufType(result_buf, type_str, tile_type);
        }
        BindVarToMlir(op->var_, result_buf);
      } else if (alias_array_update_to_input) {
        // array.update_element: alias the result Var to the input array's SSA so
        // the emitted pto.local_array_set mutates the same declare_local_array
        // storage in place (mirrors the SSA-functional -> in-place lowering).
        result_buf = GetExprAsCode(call->args_[0]);
        INTERNAL_CHECK_SPAN(!result_buf.empty(), op->span_)
            << "Internal error: array.update_element result must alias the input array SSA";
        BindVarToMlir(op->var_, result_buf);
      } else {
        // Pre-allocate a %-prefixed SSA name for non-tile backend ops (e.g., scalar
        // results like tile.getval, or i32 results like reserve_buffer / import_peer_buffer).
        // Register it in fs_->core.var_to_mlir so subsequent expressions can resolve the variable.
        result_buf = NewNamedTemp(op->var_->name_hint_);
        BindVarToMlir(op->var_, result_buf);
      }
      fs_->tile.current_result_var = op->var_;
      fs_->tile.current_result_buf = result_buf;
      fs_->tile.current_result_tile_type = result_tile_type;
      bool elide_move = false;
      if (!emit_tile_addr_ && result_tile_type && result_tile_type->memref_.has_value() &&
          !is_set_validshape && !ir::IsOp(call, "tile.extract") &&
          !ir::op_predicates::IsBufferAliasingViewOp(call->op_->name_)) {
        // Views define their result from the input; extract already prepares
        // an independent destination in its emitter. TPOP has no general-pool
        // MemRef, and set_validshape must retain its mutable input handle.
        std::string storage = result_buf;
        if (ir::IsOp(call, "tile.move") && call->args_.size() == 1) {
          const std::string source = GetExprAsCode(call->args_[0]);
          const auto source_type = ir::GetTileTypeWithMemRef(call->args_[0]->GetType());
          auto origin = [this](const std::string& ssa) {
            const auto view = fs_->tile.tile_view_names.find(ssa);
            return view == fs_->tile.tile_view_names.end() ? ssa : view->second;
          };
          // Record no-op identity before selecting a typed target. A view has
          // another SSA name but can still denote exactly the same value and
          // byte window; emitting a self-copy there is illegal on the hardware.
          elide_move =
              source == result_buf || (source_type && origin(source) == origin(result_buf) &&
                                       ShareOneMemRefWindow(source_type, result_tile_type) &&
                                       ir::structural_equal(ir::CloneTypeWithoutMemRef(source_type),
                                                            ir::CloneTypeWithoutMemRef(result_tile_type)));
          if (elide_move) storage = source;
        }
        const auto destination = PrepareTileDestination(op->var_, storage, call->op_->name_);
        fs_->tile.current_result_buf = destination.name;
      }
      if (!elide_move) VisitExpr(op->value_);
      // If codegen changed the result buffer (e.g., reshape allocated a new tile),
      // update variable mapping so subsequent references use the new buffer
      if (!fs_->tile.current_result_buf.empty() &&
          (is_set_validshape || fs_->tile.current_result_buf != result_buf)) {
        BindVarToMlir(op->var_, fs_->tile.current_result_buf);
      }
      fs_->tile.current_result_var.reset();
      fs_->tile.current_result_buf.clear();
      fs_->tile.current_result_tile_type = nullptr;
      return;
    }
  }

  // Plain tensor alias: `lhs_tensor = rhs_var` with no Call on the RHS. This
  // arises when Simplify folds an empty loop-result ForStmt into a plain
  // AssignStmt — e.g. a constant-trip `pl.pipeline`'s statically-empty main
  // loop becomes `t__rv_vN_main = t__iter_vM`. The deleted ForStmt would have
  // registered the loop-result tensor view / SSA name for its return var (see
  // VisitStmt_(ForStmtPtr) in pto_control_flow_codegen.cpp), so a later
  // tile.store into the alias can resolve its view instead of
  // GetOrCreateTensorView tripping its INTERNAL_CHECK on the synthetic var.
  // We additionally propagate the base-ptr mapping so element-wise alias
  // consumers (pl.read / pl.write / pto.store) resolve to the backing
  // pointer rather than the view SSA — as the IfStmt in-place-return path
  // (VisitStmt_(IfStmtPtr)) does for merged tensors.
  // Non-fatal: if the RHS has no registered view, fall through to the generic
  // handling rather than throwing eagerly on a view that may never be consumed.
  if (rhs_var) {
    if (As<TileType>(op->var_->GetType()) && As<TileType>(rhs_var->GetType())) {
      // Keep this provenance even for emit_tile_addr_ codegen. RegScope may
      // occur later in the function and needs to canonicalize this alias.
      fs_->tile.tile_aliases[op->var_.get()] = rhs_var;
    }
    if (ir::AsTensorTypeLike(op->var_->GetType())) {
      const std::string view = TryGetTensorView(rhs_var);
      if (!view.empty()) {
        BindTensorView(op->var_, view);
        BindVarToMlir(op->var_, view);  // view name == SSA name, as in ForStmt
        RegisterBasePtr(op->var_, GetTensorBasePtr(rhs_var));
        const std::string comm_ctx = GetCommCtxSSAFor(rhs_var.get());
        if (As<ir::DistributedTensorType>(op->var_->GetType())) {
          INTERNAL_CHECK_SPAN(!comm_ctx.empty(), op->span_)
              << "Internal error: DistributedTensor alias '" << op->var_->name_hint_ << "' from source '"
              << rhs_var->name_hint_ << "' has no CommContext binding";
        }
        RegisterCommCtxFor(op->var_, comm_ctx);
        return;
      }
    } else if (auto tile_type = As<TileType>(op->var_->GetType());
               tile_type && (!tile_type->memref_ || !emit_tile_addr_ || IsParameterBackedTile(tile_type))) {
      // Bare tile SSA alias (`lhs = rhs`) under memory_planner=PTOAS. `lhs` and
      // `rhs` denote the identical tile value, so `lhs` must resolve to `rhs`'s
      // CURRENT SSA binding. This matters when `rhs` is a view (tile.reshape /
      // tile.transpose_view) that re-pointed itself at a typed view SSA of a
      // shared buffer — e.g. the `[N, 1]` col-major reshape of a `[1, N]`
      // row-major op result, which shares the op result's MemRef. `lhs` was
      // pre-bound (GenerateFunction) to that shared handle, whose SSA is typed
      // `[1, N]`; keeping it makes a later yield of `lhs` (an `m = m_new`
      // online-softmax carry) emit a `[1, N] -> [N, 1]` write-back tmov that
      // ptoas rejects for shape mismatch. Following `rhs` binds `lhs` to the
      // `[N, 1]` view SSA so the write-back has matching src/dst shapes — the
      // same shape the `s = pl.mul(...)`-style yield (no bare alias) already
      // gets. Under PyPTO (emit_tile_addr_) the baked address already aliases
      // the two allocs, so this is a no-op there and is left untouched.
      const std::string rhs_ssa = LookupVarName(rhs_var);
      if (!rhs_ssa.empty()) {
        BindVarToMlir(op->var_, rhs_ssa);
        return;
      }
    }
  }

  fs_->core.current_expr_value = "";
  VisitExpr(op->value_);
  // Bind plain Reg aliases as well as scalar/index/CommCtx results.
  // Subsequent expressions can look up
  // this variable. N7: CommCtxType is a singleton marker; the bound SSA is the
  // matching explicit ``!pto.ptr<i64>`` ctx ptr from the func.func signature
  // (no MLIR is emitted for ``pld.system.get_comm_ctx`` — its lambda just sets
  // ``current_expr_value`` to the ctx SSA). Treating it like a scalar here lets
  // downstream ``pld.system.rank(ctx)`` / ``pld.system.nranks(ctx)`` codegen
  // resolve ``ctx`` via the standard ``GetExprAsCode(call->args_[0])`` path.
  const auto& var_type = op->var_->GetType();
  if ((As<ScalarType>(var_type) || As<ir::RegType>(var_type) || As<CommCtxType>(var_type) ||
       As<ir::AsyncSessionType>(var_type) || As<ir::AsyncEventType>(var_type)) &&
      !fs_->core.current_expr_value.empty()) {
    BindVarToMlir(op->var_, fs_->core.current_expr_value);
  }
}

// ========================================================================
// Expression visitors
// ========================================================================

void PTOCodegen::VisitExpr_(const CallPtr& op) {
  if (TryEmitVFCall(op)) return;
  if (TryEmitSimtCall(op)) return;
  if (TryEmitRegCall(op, nullptr)) return;
  if (fs_->core.buffer_ir && TryEmitBufferCall(op)) return;
  const std::string& op_name = op->op_->name_;

  CHECK(backend_ != nullptr) << "Backend must not be null; use PTOCodegen(backend) or default backend";
  const auto* op_info = backend_->GetOpInfo(op_name);
  if (op_info == nullptr) {
    ThrowNoCodegenForCall(op_name, backend_->CheckOpSupport(op_name).reason);
  }
  // Refine to the Call's own (column-accurate) span when it is genuinely nested
  // in the enclosing statement; otherwise keep the statement span, which is the
  // trustworthy one for any Call a pass rebuilt.
  SpanScope call_loc(this, SpanContains(current_span_, op->span_) ? &op->span_ : nullptr);
  if (op_info->validate_func) {
    const auto result = GetCurrentResultVar();
    (*op_info->validate_func)(op, result ? result->GetType() : nullptr);
  }
  std::string mlir_line = op_info->codegen_func(op, *this);
  if (!mlir_line.empty()) {
    Emit(mlir_line);
  }
}

// ========================================================================
// CodegenBase interface and PTO-specific helper methods
// ========================================================================

std::string PTOCodegen::GetCurrentResultTarget() const { return fs_->tile.current_result_buf; }

ir::VarPtr PTOCodegen::FindFunctionParam(const std::string& name) const {
  if (!fs_->core.current_function) return nullptr;
  for (const auto& param : fs_->core.current_function->params_) {
    if (param->name_hint_ == name) return param;
  }
  return nullptr;
}

ir::VarPtr PTOCodegen::GetCurrentResultVar() const { return fs_->tile.current_result_var; }

std::string PTOCodegen::EmitMxScaleAddress(const ir::VarPtr& data, const ir::Span& span) {
  const auto tile = As<ir::TileType>(data->GetType());
  const auto ref = tile->memref_.value_or(nullptr);
  const auto* mx = backend_->GetExtension<backend::AscendMxSpec>();
  CHECK_SPAN(mx, span) << "MX scale addressing requires an MX-capable backend";
  const auto shift = mx->scale_addr_shift;
  const auto name = LookupVarName(data);
  std::string address;
  if (ref && ref->byte_offset_ && !IsParameterBackedTile(tile) &&
      !fs_->tile.mx_scale_subview_data.count(data.get()) && !FindSubviewAncestor(name)) {
    if (auto offset = As<ir::ConstInt>(ref->byte_offset_)) {
      return GetOrEmitConstant(offset->value_ >> shift, DataType::INT64);
    }
    address = EmitTileByteAddress(ref->byte_offset_);
  } else {
    // A boxed L0 slice's descriptor holds its physical fractal address.
    CHECK_SPAN(HasDominatingTileDescriptor(name), span)
        << "Define the MX payload view before filling its corresponding scale tile";
    const auto side = tile->GetMemorySpace() == ir::MemorySpace::Left ? "left" : "right";
    const auto ptr_type = "!pto.ptr<" + GetTypeString(tile->dtype_) + ", " + side + ">";
    const auto ptr = NewTemp();
    Emit(ptr + " = pto.tile_buf_addr " + name + " : " + GetExprTypeAnnotation(data) + " -> " + ptr_type);
    address = NewTemp();
    Emit(address + " = pto.castptr " + ptr + " : " + ptr_type + " -> i64");
  }
  const auto result = NewTemp();
  Emit(result + " = arith.shrui " + address + ", " + GetOrEmitConstant(shift, DataType::INT64) + " : i64");
  return result;
}

std::vector<ir::VarPtr> PTOCodegen::ResolveTupleResultElements(const ir::VarPtr& tuple_var,
                                                               size_t arity) const {
  INTERNAL_CHECK(tuple_var) << "Internal error: ResolveTupleResultElements requires non-null tuple_var";
  std::vector<ir::VarPtr> elements(arity, nullptr);
  const auto it = fs_->tile.tuple_element_index.find(tuple_var.get());
  if (it == fs_->tile.tuple_element_index.end()) return elements;
  const size_t resolved = std::min(arity, it->second.size());
  std::copy_n(it->second.begin(), resolved, elements.begin());
  return elements;
}

std::vector<ir::VarPtr> PTOCodegen::ResolveTupleResultElements(const ir::CallPtr& op) const {
  INTERNAL_CHECK(op && op->op_)
      << "Internal error: ResolveTupleResultElements requires a call with an operator";
  const auto& entry = ir::OpRegistry::GetInstance().GetEntry(op->op_->name_);
  const size_t arity = entry.GetOutputArity();
  INTERNAL_CHECK_SPAN(arity > 1, op->span_)
      << "Internal error: '" << op->op_->name_ << "' has output arity " << arity
      << "; only a multi-output operator has tuple elements to resolve";
  return ResolveTupleResultElements(GetCurrentResultVar(), arity);
}

std::vector<PTOCodegen::TupleOutput> PTOCodegen::PrepareTupleOutputs(const ir::CallPtr& op) {
  const auto element_vars = ResolveTupleResultElements(op);
  std::vector<TupleOutput> outputs;
  outputs.reserve(element_vars.size());
  for (size_t i = 0; i < element_vars.size(); ++i) {
    // The hardware writes every destination whether or not the program reads it,
    // so a missing binding is not "an output nobody wanted" — it is a buffer the
    // intrinsic is about to scribble into with no allocation behind it.
    INTERNAL_CHECK_SPAN(element_vars[i], op->span_)
        << "Internal error: '" << op->op_->name_ << "' output " << i << " has no `<var> = tuple[" << i
        << "]` binding to name its destination";
    auto tile_type = ir::GetTileTypeWithMemRef(element_vars[i]->GetType());
    INTERNAL_CHECK_SPAN(tile_type, element_vars[i]->span_)
        << "Internal error: '" << op->op_->name_ << "' output " << i
        << " must have TileType with MemRef set by InitMemRef";
    // Eagerly allocate: the destinations are written by this instruction, before
    // the `<var> = tuple[i]` AssignStmts that would otherwise emit them. The
    // emission is idempotent, so those AssignStmts then skip re-emitting.
    EmitAllocTileForVar(element_vars[i], tile_type);
    auto destination = PrepareTileDestination(element_vars[i], GetVarName(element_vars[i]), op->op_->name_);
    BindVarToMlir(element_vars[i], destination.name);
    outputs.push_back(std::move(destination));
  }
  return outputs;
}

void PTOCodegen::Emit(const std::string& line) { stream_ << GetIndent() << line << LocSuffix() << "\n"; }

void PTOCodegen::EmitStructural(const std::string& line) { stream_ << GetIndent() << line << "\n"; }

std::string PTOCodegen::LocSuffix() const {
  if (!emit_source_loc_ || current_span_ == nullptr) return "";
  const ir::Span& span = *current_span_;
  // Without a filename there is nothing to attribute, and MLIR's FileLineColLoc
  // needs non-negative coordinates. Emitting nothing leaves the op exactly as it
  // was before locations existed (ptoas then reports the .pto line) — strictly
  // better than a misleading `loc("":0:0)`.
  if (span.filename_.empty() || !span.is_valid()) return "";
  // is_valid() admits an unknown column (-1); MLIR does not.
  const int column = span.begin_column_ > 0 ? span.begin_column_ : 1;
  return " loc(\"" + EscapeMlirString(span.filename_) + "\":" + std::to_string(span.begin_line_) + ":" +
         std::to_string(column) + ")";
}

void PTOCodegen::SetCurrentExprValue(std::string value) { fs_->core.current_expr_value = std::move(value); }

std::string PTOCodegen::GetExprAsCode(const ExprPtr& expr) {
  if (auto item = As<ir::TupleGetItemExpr>(expr);
      item && (ir::IsVecRegType(item->GetType()) || ir::IsMaskRegType(item->GetType()))) {
    auto tuple = AsVarLike(item->tuple_);
    auto it = reg_tuple_values_.find(tuple.get());
    CHECK_SPAN(inside_reg_scope_ && it != reg_tuple_values_.end() && item->index_ >= 0 &&
                   static_cast<size_t>(item->index_) < it->second.size(),
               expr->span_)
        << "Register tuple projection requires a bound result inside RegScope";
    return it->second[item->index_];
  }
  if (auto var = As<ir::Var>(expr)) {
    return GetVarName(var);
  }
  if (auto const_int = As<ir::ConstInt>(expr)) {
    return GetOrEmitConstant(const_int->value_, const_int->dtype());
  }
  if (auto const_float = As<ir::ConstFloat>(expr)) {
    return GetOrEmitConstant(const_float->value_, const_float->dtype());
  }

  // Fall back to visitor pattern for complex expressions (arithmetic, comparisons)
  fs_->core.current_expr_value = "";
  VisitExpr(expr);
  std::string result = fs_->core.current_expr_value;
  fs_->core.current_expr_value = "";
  if (!result.empty()) {
    return result;
  }

  INTERNAL_CHECK_SPAN(false, expr->span_)
      << "Internal error: PTO expression emitter produced no SSA operand for " << expr->TypeName();
}

void PTOCodegen::CheckIncoreDataTypeSupport(const DataType& dtype) const {
  const auto support = backend::CheckAscendIncoreDataTypeSupport(
      backend_->RequireExtension<backend::AscendTargetSpec>(), dtype);
  CHECK(support.status == backend::OpSupportStatus::Supported) << support.reason;
}

std::string PTOCodegen::GetTypeString(const DataType& dtype) const {
  CheckIncoreDataTypeSupport(dtype);
  return DataTypeToMLIR(dtype);
}

const ir::Var* PTOCodegen::GetVarKey(const VarPtr& var) const {
  INTERNAL_CHECK(var != nullptr) << "Internal error: variable key requested for null Var";
  return var.get();
}

void PTOCodegen::CheckExprVarsBound(const std::vector<ir::ExprPtr>& exprs, const ir::Span& span,
                                    const std::string& context) const {
  ir::var_collectors::VarDefUseCollector collector;
  for (const auto& expr : exprs) {
    collector.VisitExpr(expr);
  }
  for (const auto* var : collector.var_uses) {
    CHECK_SPAN(fs_->core.var_to_mlir.count(var) != 0, span)
        << context << " depends on unbound symbol '" << var->name_hint_
        << "'; pass a scalar, loop, or physical tensor-shape value that is available in the kernel";
  }
}

void PTOCodegen::BindVarToMlir(const VarPtr& var, const std::string& mlir_name) {
  fs_->core.var_to_mlir[GetVarKey(var)] = mlir_name;
}

void PTOCodegen::BindTensorView(const VarPtr& var, const std::string& tensor_view_name) {
  fs_->views.tensor_to_view[GetVarKey(var)] = tensor_view_name;
}

void PTOCodegen::BindVarToMemRef(const VarPtr& var, const ir::Var* base_ptr) {
  fs_->tile.var_to_memref[GetVarKey(var)] = base_ptr;
}

std::string PTOCodegen::LookupVarName(const VarPtr& var) const {
  auto key = GetVarKey(var);
  auto it = fs_->core.var_to_mlir.find(key);
  if (it != fs_->core.var_to_mlir.end()) {
    return it->second;
  }
  auto memref_it = fs_->tile.var_to_memref.find(key);
  if (memref_it != fs_->tile.var_to_memref.end()) {
    auto mlir_it = fs_->tile.memref_to_mlir.find(memref_it->second);
    if (mlir_it != fs_->tile.memref_to_mlir.end()) {
      return mlir_it->second;
    }
  }
  if (auto tile_type = ir::GetTileTypeWithMemRef(var->GetType())) {
    return GetTileBufForMemRef(ir::GetDefinedMemRef(tile_type));
  }
  for (const auto& [mapped_var, mlir_name] : fs_->core.var_to_mlir) {
    if (mapped_var && mapped_var->name_hint_ == var->name_hint_) {
      return mlir_name;
    }
  }
  return "";
}

std::string PTOCodegen::DescribeUnbindableSymbol(const VarPtr& var) const {
  auto origin = fs_->views.valid_shape_symbol_origin.find(GetVarKey(var));
  if (origin != fs_->views.valid_shape_symbol_origin.end()) {
    return "it appears only in the valid_shape of parameter '" + origin->second +
           "', and MaterializeValidShapeSymbols did not turn it into a parameter (that pass runs "
           "last in the Default strategy — a custom pass list that omits it leaves the symbol "
           "unbound)";
  }
  return "it is not a physical tensor dimension, a scalar parameter, or a loop variable of this "
         "kernel";
}

std::string PTOCodegen::GetVarName(const VarPtr& var) const {
  // An unresolvable symbol must fail here. Emitting an empty operand instead
  // produces MLIR that ptoas rejects with an opaque "expected SSA operand"
  // several stages downstream, far from the annotation that caused it.
  std::string name = LookupVarName(var);
  CHECK_SPAN(!name.empty(), var->span_)
      << "PTO codegen cannot materialize symbol '" << var->name_hint_ << "' in function '"
      << (fs_->core.current_function ? fs_->core.current_function->name_ : "<unknown>")
      << "': " << DescribeUnbindableSymbol(var)
      << ". Pass the extent as a pl.Scalar[pl.INDEX] parameter and use it in "
         "pl.load(..., valid_shape=[...]) instead of naming it in the parameter's "
         "pl.TensorView(valid_shape=...) annotation.";
  return name;
}

std::string PTOCodegen::NewTemp() {
  std::string name = std::to_string(fs_->core.temp_counter++);
  while (fs_->core.used_ssa_names.count(name)) {
    name = std::to_string(fs_->core.temp_counter++);
  }
  fs_->core.used_ssa_names.insert(name);
  return "%" + name;
}

std::string PTOCodegen::NewNamedTemp(const std::string& name) {
  // Sanitize name to be a valid MLIR SSA identifier: [a-zA-Z_][a-zA-Z0-9_$.]*
  std::string sanitized = name;
  if (!sanitized.empty()) {
    for (auto& c : sanitized) {
      if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_' && c != '.' && c != '$') {
        c = '_';
      }
    }
    if (std::isdigit(static_cast<unsigned char>(sanitized[0]))) {
      sanitized.insert(0, 1, '_');
    }
  }

  if (!sanitized.empty() && fs_->core.used_ssa_names.find(sanitized) == fs_->core.used_ssa_names.end()) {
    fs_->core.used_ssa_names.insert(sanitized);
    return "%" + sanitized;
  }
  return NewTemp();
}

void PTOCodegen::RegisterVarToMlir(const VarPtr& var, const std::string& mlir_name) {
  BindVarToMlir(var, mlir_name);
}

void PTOCodegen::RegisterTensorView(const VarPtr& var, const std::string& tensor_view_name) {
  BindTensorView(var, tensor_view_name);
}

void PTOCodegen::RegisterBasePtr(const VarPtr& var, const std::string& ptr_name, bool window_origin) {
  if (window_origin) fs_->views.window_origins.insert(ptr_name);
  if (var && !ptr_name.empty()) fs_->views.tensor_to_base_ptr[GetVarKey(var)] = ptr_name;
}

std::string PTOCodegen::GetTensorBasePtr(const VarPtr& tensor) const {
  auto it = fs_->views.tensor_to_base_ptr.find(GetVarKey(tensor));
  if (it != fs_->views.tensor_to_base_ptr.end()) return it->second;
  // For IterArg, follow initValue_ to the original tensor parameter (mirrors GetOrCreateTensorView).
  if (auto iter_arg = As<ir::IterArg>(tensor)) {
    if (auto init_var = AsVarLike(iter_arg->initValue_)) return GetTensorBasePtr(init_var);
  }
  return GetVarName(tensor);
}

int64_t PTOCodegen::GetConstIntValue(const ExprPtr& expr) const {
  if (auto const_int = As<ir::ConstInt>(expr)) {
    return const_int->value_;
  }
  LOG_ERROR << "Expected ConstInt expression";
  return 0;
}

std::string PTOCodegen::TryGetTensorView(const VarPtr& tensor_var) const {
  auto it = fs_->views.tensor_to_view.find(GetVarKey(tensor_var));
  if (it != fs_->views.tensor_to_view.end()) return it->second;
  // For IterArg, follow initValue_ chain to the original tensor parameter.
  if (auto iter_arg = As<ir::IterArg>(tensor_var)) {
    if (auto init_var = As<ir::Var>(iter_arg->initValue_)) return TryGetTensorView(init_var);
    if (auto init_iter = As<ir::IterArg>(iter_arg->initValue_)) return TryGetTensorView(init_iter);
  }
  return "";
}

ir::TensorLayout PTOCodegen::GetTensorViewLayout(const std::string& view,
                                                 const ir::TensorType& tensor) const {
  const auto& layouts = fs_->views.parameter_view_layouts;
  const auto it = layouts.find(view);
  return it == layouts.end() ? ir::tensor_view_semantics::GetTensorLayout(tensor) : it->second;
}

std::string PTOCodegen::GetOrCreateTensorView(const VarPtr& tensor_var) {
  std::string view = TryGetTensorView(tensor_var);
  INTERNAL_CHECK_SPAN(!view.empty(), tensor_var->span_)
      << "Tensor view not found for parameter: " << tensor_var->name_hint_;
  return view;
}

std::string PTOCodegen::GetTensorViewTypeString(const ir::TensorType* tensor_type) const {
  std::ostringstream oss;
  oss << "!pto.tensor_view<";
  for (size_t i = 0; i < tensor_type->shape_.size(); i++) {
    if (i > 0) oss << "x";
    oss << "?";
  }
  oss << "x" << GetTypeString(tensor_type->dtype_);
  if (tensor_type->tensor_view_ && ir::IsConvTensorLayout(tensor_type->tensor_view_->layout)) {
    oss << ", #pto.conv_layout<" << LayoutSpelling(tensor_type->tensor_view_->layout) << ">";
  }
  oss << ">";
  return oss.str();
}

std::string PTOCodegen::GetTileBufTypeString(const ir::Var* base_ptr) const {
  INTERNAL_CHECK(base_ptr != nullptr) << "Internal error: null base_ptr passed to GetTileBufTypeString";
  INTERNAL_CHECK_SPAN(fs_->tile.tile_storage_plan, base_ptr->span_)
      << "Internal error: tile type lookup by MemRef requires a tile storage plan";
  const auto& types = fs_->tile.tile_storage_plan->memref_to_tile_type;
  auto tile_it = types.find(base_ptr);
  INTERNAL_CHECK_SPAN(tile_it != types.end(), base_ptr->span_)
      << "Internal error: missing tile type for base Ptr '" << base_ptr->name_hint_ << "'";
  auto memory_space = tile_it->second->GetMemorySpace();
  INTERNAL_CHECK_SPAN(memory_space.has_value(), base_ptr->span_)
      << "Internal error: tile type must have memory_space";

  std::string loc = MemorySpaceToMLIR(*memory_space);
  auto c = ExtractTileTypeInfo(*tile_it->second, GetTypeString(tile_it->second->dtype_));
  return FormatTileBufTypeString(loc, c.dtype_str, c.rows, c.cols, c.blayout, c.slayout, c.fractal, c.pad,
                                 c.compact, c.v_row, c.v_col, c.v_row_dynamic, c.v_col_dynamic);
}

bool PTOCodegen::UsesSoftwarePipelineViewType(const ir::TileTypePtr& tile) const {
  return emit_tile_addr_ && fs_->tile.tile_storage_plan &&
         fs_->tile.tile_storage_plan->has_software_pipeline_slots && tile->memref_ &&
         GetMultiBufferRegion(*tile->memref_);
}

std::string PTOCodegen::GetTileBufTypeStringFromTileType(
    const std::shared_ptr<const ir::TileType>& tile_type) const {
  INTERNAL_CHECK(tile_type) << "Internal error: tile_type must not be null";
  // Planned slot views have no valid-shape constructor operands, so their
  // types carry the proven static extent. Unsupported regions fall back to
  // ordinary alloc_tile handles, which need dynamic validity for set_validshape.
  if (UsesSoftwarePipelineViewType(tile_type)) {
    return GetViewTileBufTypeStringFromTileType(tile_type);
  }
  auto memory_space = tile_type->GetMemorySpace();
  INTERNAL_CHECK(memory_space.has_value()) << "Internal error: tile_type must have memory_space";

  std::string loc = MemorySpaceToMLIR(*memory_space);
  auto c = ExtractTileTypeInfo(*tile_type, GetTypeString(tile_type->dtype_));
  return FormatTileBufTypeString(loc, c.dtype_str, c.rows, c.cols, c.blayout, c.slayout, c.fractal, c.pad,
                                 c.compact, c.v_row, c.v_col, c.v_row_dynamic, c.v_col_dynamic);
}

std::string PTOCodegen::GetViewTileBufTypeStringFromTileType(
    const std::shared_ptr<const ir::TileType>& tile_type) const {
  INTERNAL_CHECK(tile_type) << "Internal error: tile_type must not be null";
  auto memory_space = tile_type->GetMemorySpace();
  INTERNAL_CHECK(memory_space.has_value()) << "Internal error: tile_type must have memory_space";

  auto c = SlotTileComponents(tile_type, GetTypeString(tile_type->dtype_), true);
  return FormatTileBufTypeString(MemorySpaceToMLIR(*memory_space), c.dtype_str, c.rows, c.cols, c.blayout,
                                 c.slayout, c.fractal, c.pad, c.compact, c.v_row, c.v_col, c.v_row_dynamic,
                                 c.v_col_dynamic);
}

std::string PTOCodegen::GetExprTypeAnnotation(const ir::ExprPtr& expr) {
  if (auto var = As<ir::Var>(expr)) {
    auto key = GetVarKey(var);
    // Primary lookup: SSA name → tile_buf type (covers root allocs AND view results)
    auto mlir_it = fs_->core.var_to_mlir.find(key);
    if (mlir_it != fs_->core.var_to_mlir.end()) {
      auto ssa_it = fs_->tile.ssa_to_tile_buf_type.find(mlir_it->second);
      if (ssa_it != fs_->tile.ssa_to_tile_buf_type.end()) {
        return ssa_it->second;
      }
    }
    // Per-variable TileType: derives the type from the variable's own
    // TileType, which is correct for view op results (slice, reshape,
    // fillpad) whose type differs from the root alloc's type.
    if (auto tile_type = As<TileType>(var->GetType())) {
      if (tile_type->memref_.has_value()) {
        return GetTileBufTypeStringFromTileType(tile_type);
      }
    }
    // Fallback: var → memref → root alloc type
    auto memref_it = fs_->tile.var_to_memref.find(key);
    if (memref_it != fs_->tile.var_to_memref.end()) {
      return GetTileBufTypeString(memref_it->second);
    }
    if (auto scalar_type = As<ScalarType>(var->GetType())) {
      return GetTypeString(scalar_type->dtype_);
    }
  }
  if (auto iter_arg = As<ir::IterArg>(expr)) {
    auto key = GetVarKey(std::dynamic_pointer_cast<const ir::Var>(iter_arg));
    auto mlir_it = fs_->core.var_to_mlir.find(key);
    if (mlir_it != fs_->core.var_to_mlir.end()) {
      auto ssa_it = fs_->tile.ssa_to_tile_buf_type.find(mlir_it->second);
      if (ssa_it != fs_->tile.ssa_to_tile_buf_type.end()) {
        return ssa_it->second;
      }
    }
    if (auto tile_type = ir::GetTileTypeWithMemRef(iter_arg->GetType())) {
      return GetTileBufTypeStringFromTileType(tile_type);
    }
    auto memref_it = fs_->tile.var_to_memref.find(key);
    if (memref_it != fs_->tile.var_to_memref.end()) {
      return GetTileBufTypeString(memref_it->second);
    }
    if (auto scalar_type = As<ScalarType>(iter_arg->GetType())) {
      return GetTypeString(scalar_type->dtype_);
    }
  }
  if (auto const_float = As<ir::ConstFloat>(expr)) {
    return GetTypeString(const_float->dtype());
  }
  if (auto const_int = As<ir::ConstInt>(expr)) {
    // The SSA value produced by GetOrEmitConstant is cast back to the dtype's
    // MLIR type (via unrealized_conversion_cast for unsigned), so the use-site
    // annotation matches the declared dtype directly.
    return GetTypeString(const_int->dtype());
  }
  // Fallback: derive annotation from any ScalarType expression (e.g. Cast results,
  // arith expression results). Their SSA value carries the declared dtype.
  if (auto scalar_type = As<ScalarType>(expr->GetType())) {
    return GetTypeString(scalar_type->dtype_);
  }
  return "";
}

std::string PTOCodegen::GetCurrentResultTileBufTypeString() const {
  // A planned slot view can have a more specific type than its backing allocation.
  if (!fs_->tile.current_result_buf.empty()) {
    auto ssa_it = fs_->tile.ssa_to_tile_buf_type.find(fs_->tile.current_result_buf);
    if (ssa_it != fs_->tile.ssa_to_tile_buf_type.end()) {
      return ssa_it->second;
    }
  }
  if (fs_->tile.current_result_tile_type) {
    if (const auto& memref = fs_->tile.current_result_tile_type->memref_) {
      return GetTileBufTypeString((*memref)->base_.get());
    }
  }
  return "";
}

std::string PTOCodegen::GetCurrentResultTileBufTypeStringFromTileType() const {
  if (fs_->tile.current_result_tile_type && fs_->tile.current_result_tile_type->memref_.has_value()) {
    return GetTileBufTypeStringFromTileType(fs_->tile.current_result_tile_type);
  }
  return "";
}

std::shared_ptr<const ir::TileType> PTOCodegen::GetCurrentResultTileType() const {
  return fs_->tile.current_result_tile_type;
}

std::pair<std::string, std::string> PTOCodegen::GetCurrentResultTpopValidShapeOperands(
    bool include_full_extent) {
  if (!fs_->tile.current_result_tile_type) {
    return {"", ""};
  }

  const auto& tile_view = fs_->tile.current_result_tile_type->tile_view_;
  if (!tile_view && !include_full_extent) {
    return {"", ""};
  }

  ExprPtr valid_row_expr;
  ExprPtr valid_col_expr;
  bool has_dynamic_valid_shape = false;
  if (tile_view && !tile_view->valid_shape.empty() && tile_view->valid_shape[0]) {
    valid_row_expr = tile_view->valid_shape[0];
    has_dynamic_valid_shape = !As<ir::ConstInt>(valid_row_expr);
  }
  if (tile_view && tile_view->valid_shape.size() >= 2 && tile_view->valid_shape[1]) {
    valid_col_expr = tile_view->valid_shape[1];
    has_dynamic_valid_shape = has_dynamic_valid_shape || !As<ir::ConstInt>(valid_col_expr);
  }
  bool valid_shape_matches_shape = !valid_row_expr && !valid_col_expr;
  if (valid_row_expr && valid_col_expr) {
    const auto& shape = fs_->tile.current_result_tile_type->shape_;
    ExprPtr shape_row_expr;
    ExprPtr shape_col_expr;
    if (shape.size() >= 2) {
      shape_row_expr = shape[0];
      shape_col_expr = shape[1];
    } else if (shape.size() == 1) {
      shape_row_expr = std::make_shared<ir::ConstInt>(1, DataType::INDEX, ir::Span::unknown());
      shape_col_expr = shape[0];
    }
    valid_shape_matches_shape =
        IsSameDimExpr(valid_row_expr, shape_row_expr) && IsSameDimExpr(valid_col_expr, shape_col_expr);
  }
  if (!include_full_extent && !has_dynamic_valid_shape && valid_shape_matches_shape) {
    return {"", ""};
  }

  auto cast_scalar_to_index = [&](const std::string& ssa, const ScalarType* scalar_type) -> std::string {
    bool is_integer_or_index = scalar_type->dtype_.IsInt() || scalar_type->dtype_ == DataType::INDEX;
    CHECK(is_integer_or_index && scalar_type->dtype_.GetBit() != 1)
        << "tpop valid_shape operand must be integer or index type, got "
        << GetTypeString(scalar_type->dtype_);
    if (scalar_type->dtype_ == DataType::INDEX) {
      return ssa;
    }
    std::string idx = NewTemp();
    std::string src_type = GetTypeString(scalar_type->dtype_);
    Emit(idx + " = arith.index_cast " + ssa + " : " + src_type + " to index");
    return idx;
  };

  auto get_index_operand = [&](const ExprPtr& expr, size_t dim_idx) -> std::string {
    if (expr) {
      if (auto const_int = As<ir::ConstInt>(expr)) {
        return GetOrEmitConstant(const_int->value_, DataType::INDEX);
      }
      std::string ssa = GetExprAsCode(expr);
      if (auto scalar_type = As<ScalarType>(expr->GetType())) {
        return cast_scalar_to_index(ssa, scalar_type.get());
      }
      return ssa;
    }

    const auto& shape = fs_->tile.current_result_tile_type->shape_;
    ExprPtr shape_dim;
    if (shape.size() >= 2 && dim_idx < shape.size()) {
      shape_dim = shape[dim_idx];
    } else if (shape.size() == 1) {
      if (dim_idx == 0) {
        return GetOrEmitConstant(static_cast<int64_t>(1), DataType::INDEX);
      }
      shape_dim = shape[0];
    }
    INTERNAL_CHECK(shape_dim) << "Internal error: tpop result tile type is missing shape dim " << dim_idx;
    if (auto const_int = As<ir::ConstInt>(shape_dim)) {
      return GetOrEmitConstant(const_int->value_, DataType::INDEX);
    }
    std::string ssa = GetExprAsCode(shape_dim);
    if (auto scalar_type = As<ScalarType>(shape_dim->GetType())) {
      return cast_scalar_to_index(ssa, scalar_type.get());
    }
    return ssa;
  };

  return {get_index_operand(valid_row_expr, 0), get_index_operand(valid_col_expr, 1)};
}

}  // namespace codegen
}  // namespace pypto
