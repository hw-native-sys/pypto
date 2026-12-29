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

// Complexity exception for VF initialization validation: allocation and alias
// lookup remain indexed, but VerifyRegMemoryInitialization visits each helper
// with its call site's actual views, scalar values and initialized intervals.
// Its bound is O((N + E) log(N + E)), where E is the sum of helper-body sizes
// over VF call sites. E can be quadratic in the compact Program size when a
// large helper is reused many times. In/InOut and alias-return declarations
// alone cannot prove partially masked initialization. This exception requires
// approval under .claude/rules/pass-complexity.md before merging.

#include <algorithm>
#include <any>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_cross_core_plan.h"
#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/backend/common/buffer_type_support.h"
#include "pypto/backend/common/op_rules.h"
#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/cast_saturation.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_allocator_policy.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/program.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/transforms/utils/auto_name_utils.h"
#include "pypto/ir/transforms/utils/cross_core_memref_utils.h"
#include "pypto/ir/transforms/utils/l0c_footprint.h"
#include "pypto/ir/transforms/utils/memref_collectors.h"
#include "pypto/ir/transforms/utils/memref_utils.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/normalize_stmt_structure.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/per_kernel_memory_planner.h"
#include "pypto/ir/transforms/utils/reg_memory_analysis.h"
#include "pypto/ir/transforms/utils/reserve_buffer_utils.h"
#include "pypto/ir/transforms/utils/reserved_mat.h"
#include "pypto/ir/transforms/utils/result_alias_utils.h"
#include "pypto/ir/transforms/utils/return_lineage_utils.h"
#include "pypto/ir/transforms/utils/simplify.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/transforms/utils/vf_helpers.h"
#include "pypto/ir/transforms/utils/wrapper_call_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"
#include "pypto/ir/verifier/verifier.h"

namespace pypto {
namespace ir {

namespace {

// Each function has its own Ptr for a Group reservation. Repeated imports and
// direct SSA aliases resolve to the same local allocation, independent of dtype.
class ReservedMatStorage {
 public:
  void Track(const VarPtr& var, ExprPtr& value, const ProgramPtr& program) {
    if (!As<PtrType>(var->GetType())) return;
    if (auto source = AsVarLike(value)) {
      auto it = roots_.find(source.get());
      if (it != roots_.end()) roots_[var.get()] = it->second;
      return;
    }
    auto call = As<Call>(value);
    if (IsOp(call, "system.reserve_buffer")) {
      roots_[var.get()] = MakeRoot(var, call->GetKwarg<int>("size"));
    } else if (IsOp(call, "system.import_peer_buffer")) {
      const auto owner = call->GetKwarg<std::string>("peer_func");
      const auto name = call->GetKwarg<std::string>("name");
      auto& root = imports_[{owner, name}];
      if (!root) {
        auto func = program->GetFunction(owner);
        CHECK_SPAN(func, call->span_) << "Unknown reservation owner " << owner;
        ReserveBufferCollector collector;
        collector.VisitStmt(func->body_);
        for (const auto& decl : collector.GetReserveBuffers()) {
          if (decl.call->GetKwarg<std::string>("name") == name &&
              decl.call->GetKwarg<bool>("as_ptr", false)) {
            root = MakeRoot(var, decl.size);
            break;
          }
        }
        CHECK_SPAN(root, call->span_) << "Missing Ptr reservation " << name;
      }
      // PTOAS requires (name, peer_func) to be unique within a function.
      // Reuse the first import's SSA value as well as its allocation identity.
      if (root->base_ != var) value = root->base_;
      roots_[var.get()] = root;
    }
  }

  MemRefPtr Window(const CallPtr& call, uint64_t size) {
    auto it = roots_.find(AsVarLike(call->args_[0]).get());
    CHECK_SPAN(it != roots_.end(), call->span_) << "tile.from_buffer requires a dominating Ptr reservation";
    const auto& root = it->second;
    auto offset = As<ConstInt>(call->args_[2]);
    CHECK_SPAN(offset && offset->value_ >= 0 && size <= root->size_ &&
                   static_cast<uint64_t>(offset->value_) <= root->size_ - size,
               call->span_)
        << "tile.from_buffer window exceeds reservation capacity";
    auto& window = windows_[root->base_.get()][{offset->value_, size}];
    if (!window) window = MakeAliasingMemRef(root, offset, size, call->span_);
    return window;
  }

  void CheckJoin(const ExprPtr& lhs, const ExprPtr& rhs) const {
    if (roots_.empty()) return;
    auto a = As<TileType>(lhs->GetType());
    auto b = As<TileType>(rhs->GetType());
    auto reserved = [&](const TileTypePtr& tile) {
      return tile && tile->memref_ && roots_.count((*tile->memref_)->base_.get());
    };
    if (!reserved(a) && !reserved(b)) return;
    CHECK_SPAN(
        a && b && a->memref_ && b->memref_ && (*a->memref_)->size_ == (*b->memref_)->size_ &&
            CompareBaseAddress(*a->memref_, *b->memref_) == AddressRelation::kSame &&
            a->dtype_ == b->dtype_ && tile_view_semantics::ShapeExprListsEquivalent(a->shape_, b->shape_) &&
            tile_view_semantics::GetEffectiveTileView(*a) == tile_view_semantics::GetEffectiveTileView(*b),
        rhs->span_)
        << "Merging reserved Mat views requires the same window and compatible descriptors";
  }

  void CheckLoop(const std::vector<IterArgPtr>& args, const ControlFlowBodyPtr& body) const {
    for (size_t i = 0; i < args.size() && i < body->yield_values_.size(); ++i) {
      CheckJoin(args[i], body->yield_values_[i]);
    }
  }

 private:
  static MemRefPtr MakeRoot(const VarPtr& var, int64_t size) {
    CHECK_SPAN(size > 0, var->span_) << "Mat reservation requires positive capacity";
    return std::make_shared<MemRef>(var, int64_t{0}, static_cast<uint64_t>(size), var->span_);
  }
  std::map<const Var*, MemRefPtr> roots_;
  std::map<std::pair<std::string, std::string>, MemRefPtr> imports_;
  std::map<const Var*, std::map<std::pair<int64_t, uint64_t>, MemRefPtr>> windows_;
};

// A FIFO receive or a group reservation supplies storage outside the local
// allocation pool. Track the defining handle through views and writebacks so
// allocation and HasMemRefs can distinguish two borrowed branch inputs.
class BorrowedTileRoots {
 public:
  [[nodiscard]] const Var* Find(const ExprPtr& value) const {
    auto var = AsVarLike(value);
    auto it = roots_.find(var.get());
    return it == roots_.end() ? nullptr : it->second;
  }

  [[nodiscard]] const Var* Definition(const VarPtr& result, const ExprPtr& value) const {
    const auto call = As<Call>(value);
    if (op_predicates::IsTPop(call)) return result.get();
    if (IsOp(call, "tile.bind_reserved_mat") && call->args_.size() == 2) {
      // The scalar declaration identifies the storage. Each result still keeps
      // its own descriptor, including its dtype and physical NZ extent.
      auto address = AsVarLike(call->args_.front());
      if (auto root = Find(address)) return root;
      return address.get();
    }
    return Find(op_predicates::GetBufferAliasSource(value));
  }

  void TrackAddress(const VarPtr& result, const ExprPtr& value) {
    if (!As<ScalarType>(result->GetType())) return;
    const auto call = As<Call>(value);
    if (IsOp(call, "system.import_peer_buffer")) {
      auto key =
          std::make_pair(call->GetKwarg<std::string>("peer_func", ""), call->GetKwarg<std::string>("name"));
      Bind(result, imports_.try_emplace(key, result.get()).first->second);
    } else if (IsOp(call, "system.reserve_buffer")) {
      Bind(result, result.get());
    } else if (AsVarLike(value)) {
      BindAlias(result, value);
    }
  }

  void Bind(const VarPtr& result, const Var* root) {
    if (root) roots_[result.get()] = root;
  }

  void BindAlias(const VarPtr& result, const ExprPtr& source) { Bind(result, Find(source)); }

 private:
  std::map<std::pair<std::string, std::string>, const Var*> imports_;
  std::map<const Var*, const Var*> roots_;
};

// Track declared tensor aliases and VF tile returns across tuple copies and control flow.
// A null field has no common operand and uses ordinary projection lowering.
class TupleResultStorage {
 public:
  struct Storage {
    TypePtr type;
    const Var* root = nullptr;  // Canonical FIFO receive or reservation handle.
  };

  void Record(const VarPtr& result, const std::vector<ExprPtr>& args, const BorrowedTileRoots& borrowed) {
    auto& fields = fields_[result.get()];
    fields.clear();
    fields.reserve(args.size());
    for (const auto& arg : args) {
      fields.push_back(arg ? Storage{arg->GetType(), borrowed.Find(arg)} : Storage{});
    }
  }

  [[nodiscard]] const std::vector<Storage>* Find(const ExprPtr& value) const {
    auto var = AsVarLike(value);
    auto it = fields_.find(var.get());
    return it == fields_.end() ? nullptr : &it->second;
  }

  void Copy(const VarPtr& result, const ExprPtr& source) {
    if (const auto* fields = Find(source)) fields_[result.get()] = *fields;
  }

  [[nodiscard]] const Storage* Project(const ExprPtr& value) const {
    auto item = As<TupleGetItemExpr>(value);
    if (!item) return nullptr;
    const auto* fields = Find(item->tuple_);
    if (!fields) return nullptr;
    INTERNAL_CHECK_SPAN(item->index_ >= 0 && static_cast<size_t>(item->index_) < fields->size(), item->span_)
        << "Internal error: tuple result projection out of bounds";
    const auto& field = (*fields)[item->index_];
    return field.type ? &field : nullptr;
  }

  void Join(const VarPtr& result, const ExprPtr& lhs, const ExprPtr& rhs) {
    const auto* left = Find(lhs);
    const auto* right = Find(rhs);
    if (!left || !right || left->size() != right->size()) return;
    auto fields = *left;
    auto tuple = As<TupleType>(result->GetType());
    INTERNAL_CHECK_SPAN(tuple && tuple->types_.size() == fields.size(), result->span_)
        << "Internal error: tuple result arity changed at control-flow join";
    for (size_t i = 0; i < fields.size(); ++i) {
      auto& field = fields[i];
      const auto& other = (*right)[i];
      if (field.type == other.type && field.root == other.root) continue;
      if (field.root && field.root == other.root) {
        // Different views can borrow one slot. Preserve the join's logical
        // view rather than imposing one branch's metadata on both paths.
        field.type =
            CloneTypeWithMemRef(tuple->types_[i], std::nullopt, As<TileType>(field.type)->memory_space_);
      } else {
        field = {};
      }
    }
    fields_[result.get()] = std::move(fields);
  }

  void JoinBranches(const IfStmtPtr& branch) {
    for (size_t i = 0; i < branch->return_vars_.size(); ++i) {
      if (As<TupleType>(branch->return_vars_[i]->GetType())) {
        Join(branch->return_vars_[i], branch->then_body_->yield_values_[i],
             branch->else_body_->yield_values_[i]);
      }
    }
  }

  void JoinLoop(const std::vector<VarPtr>& results, const std::vector<IterArgPtr>& carries,
                const ControlFlowBodyPtr& body) {
    for (size_t i = 0; i < results.size(); ++i) {
      if (As<TupleType>(results[i]->GetType())) Join(results[i], carries[i], body->yield_values_[i]);
    }
  }

 private:
  std::map<const Var*, std::vector<Storage>> fields_;
};

/// Byte envelope of a static slice of an NZ-boxed accumulator (L0C) parent.
///
/// L0C stores 16x16 boxes column of boxes first, so the envelope is measured in
/// whole boxes, not in row-major-dense elements: it runs from the window's first
/// box to the end of its last one. The result is origin-independent, so it can
/// be derived from the shapes alone exactly like the row-major form below.
///
/// Only reached for the windows ``GetSliceAccumulatorGeometry`` accepts — full
/// parent row extent, box-aligned column origin — and for those the envelope is
/// not an approximation at all: the window's box columns are consecutive, so the
/// envelope is exactly the ``cols * rows * elem_bytes`` it occupies, and two
/// disjoint column windows therefore read as disjoint to lifetime analysis. A row
/// window would be strided and its envelope a gross over-approximation; that is
/// one of the reasons the guard excludes it rather than the other way round.
std::optional<uint64_t> StaticAccSliceViewSpanBytes(
    const tile_view_semantics::AccumulatorTileGeometry& geometry, const ShapedTypePtr& parent,
    const MakeTuplePtr& requested_shape, const DataType& dtype) {
  if (requested_shape->elements_.size() != 2 || parent->shape_.size() != 2) return std::nullopt;

  const std::array<int64_t, 2> box_extent = {geometry.box.rows, geometry.box.cols};
  const std::array<int64_t, 2> strides = {geometry.row_stride, geometry.col_stride};

  uint64_t last_box_start = 0;
  for (size_t i = 0; i < requested_shape->elements_.size(); ++i) {
    auto parent_dim = As<ConstInt>(parent->shape_[i]);
    auto view_dim = As<ConstInt>(requested_shape->elements_[i]);
    if (!parent_dim || !view_dim || view_dim->value_ <= 0 || view_dim->value_ > parent_dim->value_) {
      return std::nullopt;
    }
    // Round up: a window narrower than one box still occupies a whole box.
    const int64_t boxes = (view_dim->value_ + box_extent[i] - 1) / box_extent[i];
    const uint64_t contribution = static_cast<uint64_t>(boxes - 1) * static_cast<uint64_t>(box_extent[i]) *
                                  static_cast<uint64_t>(strides[i]);
    if (last_box_start > std::numeric_limits<uint64_t>::max() - contribution) return std::nullopt;
    last_box_start += contribution;
  }

  const uint64_t box_elements = static_cast<uint64_t>(geometry.box_elements);
  if (last_box_start > std::numeric_limits<uint64_t>::max() - box_elements) return std::nullopt;
  return storage_size::StaticStorageBytes(last_box_start + box_elements, dtype);
}

// The positive-stride descriptor covers a byte envelope, including its gaps.
// Only the individual addresses selected by the descriptor are read/written.
std::optional<uint64_t> StaticTensorViewSpanBytes(const TensorTypePtr& tensor,
                                                  const std::vector<ExprPtr>& shape) {
  const auto& view = tensor->tensor_view_;
  INTERNAL_CHECK(view && view->stride.size() == shape.size()) << "Tensor view stride rank mismatch";
  uint64_t elements = 1;
  for (size_t i = 0; i < shape.size(); ++i) {
    const auto extent = As<ConstInt>(shape[i]);
    const auto stride = As<ConstInt>(view->stride[i]);
    if (!extent || !stride || extent->value_ <= 0 || stride->value_ <= 0) return std::nullopt;
    uint64_t term;
    if (__builtin_mul_overflow(static_cast<uint64_t>(extent->value_ - 1),
                               static_cast<uint64_t>(stride->value_), &term) ||
        __builtin_add_overflow(elements, term, &elements)) {
      return std::nullopt;
    }
  }
  return storage_size::StaticStorageBytes(elements, tensor->dtype_);
}

/// Byte envelope touched by a static packed slice, relative to its first
/// element. This is deliberately distinct from the physical allocation size:
/// L0C row padding belongs to the root allocation and must not be applied again
/// to a view beginning part-way through that allocation.
std::optional<uint64_t> StaticSliceViewSpanBytes(const CallPtr& call, const ShapedTypePtr& parent,
                                                 const ShapedTypePtr& view) {
  if (!call || (!IsOp(call, "tensor.slice") && !IsOp(call, "tile.slice"))) return std::nullopt;
  if (!parent || !view || call->args_.size() < 3) return std::nullopt;
  // Use the requested pre-drop shape rather than the result rank so
  // tile.slice(..., drop_dims=...) keeps the parent strides of dimensions that
  // disappear from the result type.
  auto requested_shape = As<MakeTuple>(call->args_[1]);
  if (!requested_shape || parent->shape_.size() != requested_shape->elements_.size()) {
    return std::nullopt;
  }

  auto tensor = AsTensorTypeLike(parent);
  auto indices = As<TupleType>(call->args_[2]->GetType());
  if (indices &&
      HasRectangularSliceStrides(tensor, requested_shape->elements_.size(), indices->types_.size())) {
    auto extents = requested_shape->elements_;
    const auto offsets = ExtractTupleElements(call->args_[2], indices->types_.size());
    // A padded or clamped rectangle can extend past the parent; its GM
    // envelope ends at the final physical element available on each axis.
    for (size_t i = 0; i < extents.size(); ++i) {
      auto bound = As<ConstInt>(parent->shape_[i]);
      auto start = As<ConstInt>(offsets[i]);
      auto extent = As<ConstInt>(extents[i]);
      if (bound && start && extent && start->value_ >= 0 && bound->value_ >= 0) {
        const int64_t available = bound->value_ - start->value_;
        if (available < extent->value_) extents[i] = MakeIndexConst(std::max<int64_t>(0, available));
      }
    }
    return StaticTensorViewSpanBytes(tensor, extents).value_or(0);
  }

  // Keep the span in the same layout model as the byte offset that
  // ComputeViewByteOffset produced for this very slice — same predicate, same
  // inputs. Mixing the two would leave the MemRef internally inconsistent.
  if (auto geometry = GetSliceAccumulatorGeometry(call, parent)) {
    return StaticAccSliceViewSpanBytes(*geometry, parent, requested_shape, view->dtype_);
  }

  uint64_t max_linear_offset = 0;
  uint64_t stride = 1;
  for (size_t rev = 0; rev < parent->shape_.size(); ++rev) {
    const size_t i = parent->shape_.size() - 1 - rev;
    auto parent_dim = As<ConstInt>(parent->shape_[i]);
    auto view_dim = As<ConstInt>(requested_shape->elements_[i]);
    if (!parent_dim || !view_dim || parent_dim->value_ <= 0 || view_dim->value_ <= 0 ||
        view_dim->value_ > parent_dim->value_) {
      return std::nullopt;
    }

    const uint64_t parent_extent = static_cast<uint64_t>(parent_dim->value_);
    const uint64_t view_extent = static_cast<uint64_t>(view_dim->value_);
    if (view_extent - 1 > std::numeric_limits<uint64_t>::max() / stride) return std::nullopt;
    const uint64_t contribution = (view_extent - 1) * stride;
    if (max_linear_offset > std::numeric_limits<uint64_t>::max() - contribution) return std::nullopt;
    max_linear_offset += contribution;
    if (rev + 1 < parent->shape_.size()) {
      if (stride > std::numeric_limits<uint64_t>::max() / parent_extent) return std::nullopt;
      stride *= parent_extent;
    }
  }

  if (max_linear_offset == std::numeric_limits<uint64_t>::max()) return std::nullopt;
  return storage_size::StaticStorageBytes(max_linear_offset + 1, view->dtype_);
}

// ============================================================================
// Compiler-owned PTO level3 scratch
// ============================================================================

// Compiler-owned PTO level3 scratch (A2/A3 under PyPTO/DSA-RP planners only).
constexpr int64_t kA2A3CiScratchColsInt32 = 192;
constexpr int64_t kA2A3CiScratchColsInt16 = 448;

ExprPtr MakeStaticShape(const std::vector<int64_t>& dims, const Span& span) {
  std::vector<ExprPtr> elements;
  elements.reserve(dims.size());
  for (int64_t dim : dims) {
    elements.push_back(std::make_shared<ConstInt>(dim, DataType::INDEX, span));
  }
  return std::make_shared<MakeTuple>(std::move(elements), span);
}

// A private tile.create used only as scratch can keep its allocation. Other
// uses (including view construction and loop initializers) may require a
// differently typed native window parent over the same storage.
class PrivateScratchAnalysis : public IRVisitor {
 public:
  explicit PrivateScratchAnalysis(const StmtPtr& body) { VisitStmt(body); }

  [[nodiscard]] bool IsPrivate(const ExprPtr& expression) const {
    const auto var = AsVarLike(expression);
    const auto tile = var ? As<TileType>(var->GetType()) : nullptr;
    return var && created_.count(var.get()) && !other_uses_.count(var.get()) && tile &&
           (!tile->memref_ || !(*tile->memref_)->is_pinned_);
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& statement) override {
    if (IsOp(As<Call>(statement->value_), "tile.create")) created_.insert(statement->var_.get());
    VisitExpr(statement->value_);
  }
  void VisitExpr_(const CallPtr& call) override {
    for (size_t i = 0; i < call->args_.size(); ++i) {
      if (i != 2 || !IsOp(call, "tile.gather_compare")) VisitExpr(call->args_[i]);
    }
  }
  void VisitVarLike_(const VarPtr& var) override { other_uses_.insert(var.get()); }
  void VisitExpr_(const IterArgPtr& argument) override { other_uses_.insert(argument.get()); }
  void VisitLoopStmt_(const LoopStmtPtr& loop) override {
    for (const auto& argument : loop->iter_args_) VisitExpr(argument->initValue_);
    IRVisitor::VisitLoopStmt_(loop);
  }

 private:
  std::set<const Var*> created_;
  std::set<const Var*> other_uses_;
};

struct PtoScratchSpec {
  ExprPtr shape;
  DataType dtype;
  std::string name_component;
  std::optional<size_t> replace_arg = std::nullopt;
};

/// Materialize scratch before MemRef collection.
///
/// In addressless A2/A3 code, aliased gather scratch gets a private allocation.
/// Workspace operands carry no caller-readable result (the registry contract),
/// so no copy is needed. This keeps native window parents valid in both Tile
/// and Buffer IR without moving allocations into either emitter.
///
/// Optional compiler-owned scratch (`tile.ci`, narrowing `tile.cast`, required
/// `tile.sort32`) is inserted only when absent. Caller-owned tmp operands on
/// `tile.sel` / `tile.sels` / `tile.prelu` are preserved when present; those
/// ops require an explicit tmp in the IR, so this pass never synthesizes one
/// for them. `tile.col_sum` / `tile.row_expand_add` likewise keep caller tmp.
class MaterializePtoScratchMutator : public IRMutator {
 public:
  MaterializePtoScratchMutator(const backend::Backend* target, bool requires_level3_tmp_scratch,
                               const StmtPtr& addressless_body = nullptr)
      : backend_(target),
        addressless_(addressless_body != nullptr),
        requires_level3_tmp_scratch_(requires_level3_tmp_scratch) {
    if (addressless_ && requires_level3_tmp_scratch_) private_scratch_.emplace(addressless_body);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    auto call = As<Call>(op->value_);
    if (!call) return IRMutator::VisitStmt_(op);

    if (IsOp(call, "tile.tquant_mx_raw")) {
      // TQUANT clears padded B16 columns in place. Those bytes may still be valid in a parent view.
      const auto src = As<TileType>(call->args_[0]->GetType());
      if (src->dtype_ != DataType::FP32 && !AreExprsEqual(GetValidShape(src)[1], src->shape_[1])) {
        auto copy = OpRegistry::GetInstance().Create("tile.move", {call->args_[0]},
                                                     {{"target_memory", MemorySpace::Vec}}, call->span_);
        return BindScratch(op, call, copy, "mx_src", 0);
      }
    }

    auto spec = GetScratchSpec(call, op->span_);
    if (!spec.has_value()) return IRMutator::VisitStmt_(op);

    std::vector<std::pair<std::string, std::any>> kwargs = {
        {"dtype", spec->dtype},
        {"target_memory", MemorySpace::Vec},
    };
    auto scratch_create = OpRegistry::GetInstance().Create("tile.create", {spec->shape}, kwargs, call->span_);
    return BindScratch(op, call, scratch_create, spec->name_component, spec->replace_arg);
  }

 private:
  StmtPtr BindScratch(const AssignStmtPtr& op, const CallPtr& call, const ExprPtr& init,
                      const std::string& name_component, std::optional<size_t> replace_arg) {
    const std::string scratch_name =
        auto_name::BuildName(auto_name::GetBaseName(op->var_->name_hint_), name_component, "tmp",
                             static_cast<int>(scratch_counter_++));
    auto scratch_var = std::make_shared<Var>(scratch_name, init->GetType(), op->span_);
    auto scratch_assign = std::make_shared<AssignStmt>(scratch_var, init, op->span_);

    std::vector<ExprPtr> args = call->args_;
    if (replace_arg) {
      args[*replace_arg] = scratch_var;
    } else {
      args.push_back(scratch_var);
    }
    auto new_call = std::make_shared<Call>(call->op_, std::move(args), call->kwargs_, call->attrs_,
                                           call->GetType(), call->span_);
    auto new_assign = MutableCopy(op);
    new_assign->value_ = std::move(new_call);
    return SeqStmts::Flatten({std::move(scratch_assign), std::move(new_assign)}, op->span_);
  }

  std::optional<PtoScratchSpec> GetScratchSpec(const CallPtr& call, const Span& span) const {
    if (addressless_) {
      if (!private_scratch_ || !IsOp(call, "tile.gather_compare") || call->args_.size() != 3 ||
          private_scratch_->IsPrivate(call->args_[2])) {
        return std::nullopt;
      }
      const auto workspace = backend::StaticLogicalBufferDescriptor(call->args_[2]->GetType());
      // Preserve caller validation: do not silently repair invalid shapes,
      // layouts, validity, or capacity while isolating an otherwise dense alias.
      if (!backend::IsAlignedDenseVecBuffer(workspace) || workspace->dtype_ != DataType::UINT8 ||
          workspace->shape_[0] != 1 || workspace->valid_shape_ != workspace->shape_) {
        return std::nullopt;
      }
      return PtoScratchSpec{MakeStaticShape(workspace->shape_, span), DataType::UINT8, "gather", 2};
    }
    if (IsOp(call, "tile.ci") && call->args_.size() == 2) {
      if (!requires_level3_tmp_scratch_) return std::nullopt;
      auto result_type = As<TileType>(call->GetType());
      INTERNAL_CHECK_SPAN(result_type, span) << "tile.ci result must be TileType before InitMemRef";
      // PTOAS v0.60 level3 TCI tmp width: 192 FP32 cols for 32-bit dst, 448 for 16-bit dst.
      const int64_t cols =
          result_type->dtype_.GetBit() == 32 ? kA2A3CiScratchColsInt32 : kA2A3CiScratchColsInt16;
      return PtoScratchSpec{MakeStaticShape({1, cols}, span), DataType::FP32, "ci"};
    }

    if (IsOp(call, "tile.cast") && call->args_.size() == 1) {
      auto src_type = As<TileType>(call->args_[0]->GetType());
      INTERNAL_CHECK_SPAN(src_type, span) << "tile.cast source must be TileType before InitMemRef";
      const DataType dst = call->GetKwarg<DataType>("target_type");
      // Ask the backend whether this conversion needs scratch. Caller-provided
      // scratch is preserved because this arm only handles one-argument casts.
      const bool saturating = GetEmittedSaturationMode(call) == static_cast<int>(SaturationMode::kOn);
      const auto plan =
          backend_->PlanOpScratch("tile.cast", {src_type->dtype_, std::nullopt, dst, saturating, src_type});
      INTERNAL_CHECK_SPAN(plan, span) << "Internal error: tile.cast scratch rule is not registered";
      if (plan->status == backend::OpScratchStatus::NotRequired) return std::nullopt;
      CHECK_SPAN(plan->status == backend::OpScratchStatus::Required, span) << "InitMemRef: " << plan->reason;
      INTERNAL_CHECK_SPAN(plan->spec, span) << "Internal error: required cast scratch has no spec";
      const auto& spec = *plan->spec;
      return PtoScratchSpec{MakeStaticShape({spec.rows, spec.cols}, span), spec.dtype, "tcvt"};
    }

    if (IsOp(call, "tile.sort32") && call->args_.size() == 2) {
      auto src_type = As<TileType>(call->args_[0]->GetType());
      INTERNAL_CHECK_SPAN(src_type, span) << "tile.sort32 source must be TileType before InitMemRef";
      const auto valid_shape = GetValidShape(src_type);
      INTERNAL_CHECK_SPAN(valid_shape.size() == 2, span)
          << "tile.sort32 source must have a 2D valid_shape before InitMemRef";
      auto valid_cols = As<ConstInt>(valid_shape[1]);
      if (valid_cols && valid_cols->value_ % 32 == 0) return std::nullopt;
      return PtoScratchSpec{std::make_shared<MakeTuple>(src_type->shape_, span), src_type->dtype_, "sort32"};
    }

    return std::nullopt;
  }

  const backend::Backend* backend_;
  std::optional<PrivateScratchAnalysis> private_scratch_;
  bool addressless_;
  bool requires_level3_tmp_scratch_ = false;
  std::size_t scratch_counter_ = 0;
};

// ============================================================================
// Author-declared allocations (`pl.Tile[..., pl.MemRef("name"), ...]`)
// ============================================================================

/// Round @p value up to a multiple of power-of-two @p alignment without wrapping.
uint64_t AlignUp(uint64_t value, uint64_t alignment, const Span& span) {
  INTERNAL_CHECK_SPAN(alignment > 0 && (alignment & (alignment - 1)) == 0, span)
      << "Internal error: alignment must be a positive power of two, got " << alignment;
  const uint64_t mask = alignment - 1;
  CHECK_SPAN(value <= std::numeric_limits<uint64_t>::max() - mask, span)
      << "Declared allocation size " << value << " overflows when aligned to " << alignment << " bytes";
  return (value + mask) & ~mask;
}

/// Slot alignment required for a cross-core shared declaration in @p space.
///
/// Mat (L1) cross-core accesses require 512 B fractal/FIXPIPE alignment.
/// Vec (UB) stays strictly at 32 B so tight UB budgets (e.g. o_proj) do not
/// overflow.
uint64_t CrossCoreSlotAlignment(const MemoryAllocatorPolicy& policy, MemorySpace space) {
  return std::max(policy.AlignAddress(1, space), CrossCoreBaseAlignment(space));
}

/// Slot geometry derived for one declared allocation.
struct DeclaredAlloc {
  std::optional<MemorySpace> space;
  MemRefScope scope = MemRefScope::kLocal;
  uint64_t slot_alignment = 1;
  uint64_t slot_bytes = 0;          ///< Explicit fixed slot capacity before alignment; 0 if auto-inferred.
  uint64_t max_raw_slot_bytes = 0;  ///< Unaligned max(sub_offset + phys_bytes) across bindings.
  uint64_t slot_size = 0;  ///< Bytes per slot — aligned (slot_bytes > 0 ? slot_bytes : max_raw_slot_bytes).
  /// How many slots the author declared; 0 until the first binding records it.
  /// The sentinel must be a value a real declaration can never carry — 1 would
  /// collide with an ordinary unsubscripted declaration, and a later, genuinely
  /// different count would then overwrite it instead of tripping the mismatch
  /// check. `Record` rejects anything below 1, so 0 is safe.
  uint64_t slot_count = 0;
  std::string base_name;  ///< Author-declared base name used to link Group pairs.
  std::optional<Span> first_span;
  std::optional<std::string> shared_id;
  bool is_remote = false;
  VarPtr misaligned_view;

  [[nodiscard]] Span FirstSpan() const { return first_span.value_or(Span::unknown()); }

  /// Total bytes to allocate: every slot is the same size and they sit contiguously,
  /// which is what makes `slot_index * slot_size` a valid offset.
  ///
  /// Both factors are author-controlled (`slots=N` and the bound tile's shape), so
  /// the product is checked rather than assumed: wrapping would turn an absurd
  /// request into a *small* allocation and hand out addresses inside it.
  [[nodiscard]] uint64_t TotalSize() const {
    CHECK(slot_count == 0 || slot_size <= std::numeric_limits<uint64_t>::max() / slot_count)
        << "Declared allocation is too large: " << slot_count << " slots of " << slot_size
        << " bytes overflows a 64-bit size";
    return slot_size * slot_count;
  }
};

/// Base Ptr of a declared allocation -> its slot geometry.
using DeclaredAllocMap = std::map<const Var*, DeclaredAlloc>;

/// The declared-allocation MemRef `type` carries, or null when it carries none.
///
/// `MemRef::is_pinned_` is what tells an author's declaration apart from a
/// compiler allocation: re-parsing a post-allocation dump also puts MemRefs on
/// TileTypes, and those are the compiler's. Keying on an explicit field rather
/// than on "we are standing before InitMemRef" keeps the classification a
/// property of the data, so a dump can be reparsed and re-run without its
/// allocations turning into declared ones.
///
/// Returning the MemRef (not just its base) spares every caller a second,
/// unchecked unwrap of the same optional.
MemRefPtr GetDeclaredAlloc(const TypePtr& type) {
  auto tile_type = As<TileType>(type);
  if (!tile_type || !tile_type->memref_.has_value()) return nullptr;
  const auto& memref = *tile_type->memref_;
  if (!memref->base_ || !memref->is_pinned_) return nullptr;
  return memref;
}

/// A cast must use the same lane count for its source and output, even when
/// their element widths imply different minimum numbers of lanes per block.
class VectorCastAlignment : public IRVisitor {
 public:
  explicit VectorCastAlignment(bool enabled) : enabled(enabled) {}
  const bool enabled;
  std::map<int64_t, int64_t> block_by_extent;

 protected:
  void VisitExpr_(const CallPtr& call) override {
    if (IsOp(call, "tile.cast") && !call->args_.empty()) {
      const auto src = As<TileType>(call->args_[0]->GetType());
      const auto dst = As<TileType>(call->GetType());
      if (src && dst && src->shape_.size() == 2 && !src->dtype_.IsPackedFp4() && !dst->dtype_.IsPackedFp4()) {
        const auto rows = As<ConstInt>(src->shape_[0]);
        const auto cols = As<ConstInt>(src->shape_[1]);
        if (rows && cols && (rows->value_ == 1 || cols->value_ == 1)) {
          auto& min_block = block_by_extent[std::max(rows->value_, cols->value_)];
          const auto bytes = std::min(src->dtype_.GetByte(), dst->dtype_.GetByte());
          min_block = std::max(min_block, static_cast<int64_t>(32 / bytes));
        }
      }
    }
    IRVisitor::VisitExpr_(call);
  }
};

/// Size the singleton axis pitch at allocation time, after logical shape inference.
TypePtr WithVectorPitch(const TypePtr& type, const VectorCastAlignment& vectors,
                        uint64_t available_bytes = std::numeric_limits<uint64_t>::max()) {
  const auto tile = As<TileType>(type);
  if (!vectors.enabled || !tile || tile->GetMemorySpace() != MemorySpace::Vec || tile->shape_.size() != 2 ||
      tile->dtype_.GetBit() < 8 || tile->dtype_.IsPackedFp4()) {
    return type;
  }
  auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  if (!view.stride.empty() || view.start_offset || view.slayout != TileLayout::none_box ||
      view.compact != CompactMode::null) {
    return type;
  }
  const auto rows = As<ConstInt>(tile->shape_[0]);
  const auto cols = As<ConstInt>(tile->shape_[1]);
  if (!rows || !cols || rows->value_ <= 0 || cols->value_ <= 0) return type;
  const bool column = view.blayout == TileLayout::col_major;
  if ((column ? cols : rows)->value_ != 1) return type;
  const auto extent = (column ? rows : cols)->value_;
  auto block = static_cast<int64_t>(32 / tile->dtype_.GetByte());
  if (const auto it = vectors.block_by_extent.find(extent); it != vectors.block_by_extent.end()) {
    block = std::max(block, it->second);
  }
  if (extent % block == 0) return type;
  CHECK_SPAN(extent <= std::numeric_limits<int64_t>::max() - block + 1, rows->span_)
      << "Vec vector pitch overflow";
  const int64_t padded = (extent + block - 1) / block * block;
  // A view or carry can borrow only the bytes its original allocation owns.
  if (static_cast<uint64_t>(padded) > available_bytes / tile->dtype_.GetByte()) return type;
  auto stride = std::make_shared<ConstInt>(padded, DataType::INDEX, rows->span_);
  const auto one = column ? cols : rows;
  view.stride = column ? std::vector<ExprPtr>{one, stride} : std::vector<ExprPtr>{stride, one};
  return std::make_shared<TileType>(tile->shape_, tile->dtype_, tile->memref_, view, tile->GetMemorySpace());
}

/// A zero-origin prefix of an unpacked Vec vector can use its first physical block.
bool IsDenseVectorPrefix(const CallPtr& call, const ShapedTypePtr& parent, const ExprPtr& offset) {
  const auto tile = As<TileType>(parent);
  const auto start = As<ConstInt>(offset);
  if (!IsOp(call, "tile.slice") || !tile || tile->GetMemorySpace() != MemorySpace::Vec ||
      tile->shape_.size() != 2 || !start || start->value_ != 0) {
    return false;
  }
  const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
  const auto singleton = As<ConstInt>(tile->shape_[view.blayout == TileLayout::col_major ? 1 : 0]);
  return singleton && singleton->value_ == 1 && view.slayout == TileLayout::none_box &&
         view.compact == CompactMode::null && !view.start_offset &&
         (view.stride.empty() || tile_view_semantics::DenseVectorPitch(*tile));
}

/// Collect every declared allocation in a function, deriving each one's size
/// (the largest bound tile) and checking the bound tiles agree on memory space.
class DeclaredAllocCollector : public IRVisitor {
 public:
  DeclaredAllocCollector(const backend::Backend* target, const VectorCastAlignment& align_vectors,
                         const StmtPtr& body)
      : backend_(target),
        align_vectors_(align_vectors),
        policy_(target ? target->CreateMemoryAllocatorPolicy()
                       : std::make_unique<DefaultMemoryAllocatorPolicy>()),
        mx_fp8_bases_(memref_collectors::CollectMxFp8Bases(body, &has_unbound_mx_fp8_)) {
    INTERNAL_CHECK(policy_) << "Backend::CreateMemoryAllocatorPolicy() returned null";
  }

  DeclaredAllocMap buffers;

  // Every binding reaches this pass on a Var's type, so one VarLike override
  // covers assignment LHSs and iter_args alike. Parameters are NOT visited —
  // the traversal starts at the body — which is sound because the parser refuses
  // a one-argument `pl.MemRef(...)` in a parameter annotation, so no declaration
  // can arrive on a param.
  void VisitVarLike_(const VarPtr& op) override {
    if (op) Record(op);
    IRVisitor::VisitVarLike_(op);
  }

 private:
  void Record(const VarPtr& var) {
    auto binding = GetDeclaredAlloc(var->GetType());
    if (!binding) return;
    const VarPtr& base = binding->base_;
    auto tile_type = As<TileType>(var->GetType());

    if (binding->declared_space_.has_value() && tile_type->memory_space_.has_value()) {
      CHECK_SPAN(*binding->declared_space_ == *tile_type->memory_space_, var->span_)
          << "Tile '" << var->name_hint_ << "' bound to the declared allocation '" << base->name_hint_
          << "' is in " << MemorySpaceToString(*tile_type->memory_space_)
          << ", conflicting with the allocation's declared space "
          << MemorySpaceToString(*binding->declared_space_);
    }
    const std::optional<MemorySpace> explicit_space =
        binding->declared_space_.has_value() ? binding->declared_space_ : tile_type->memory_space_;
    const MemorySpace space = explicit_space.value_or(MemorySpace::DDR);
    auto size = utils::StaticPhysicalAllocationBytes(As<TileType>(WithVectorPitch(tile_type, align_vectors_)),
                                                     space, backend_);
    CHECK_SPAN(size.has_value(), var->span_)
        << "Tile '" << var->name_hint_ << "' is bound to the declared allocation '" << base->name_hint_
        << "' but has a dynamic shape; a declared allocation must be sized at compile time";

    CHECK_SPAN(binding->slot_count_ >= 1, var->span_)
        << "Declared allocation '" << base->name_hint_ << "' must have at least one slot, got "
        << binding->slot_count_;

    auto& alloc = buffers[base.get()];
    if (alloc.slot_count == 0) {
      alloc.slot_count = binding->slot_count_;
      alloc.base_name = base->name_hint_;
      alloc.first_span.emplace(var->span_);
    }
    CHECK_SPAN(alloc.slot_count == binding->slot_count_, var->span_)
        << "References to the declared allocation '" << base->name_hint_
        << "' disagree on how many slots it has (" << alloc.slot_count << " vs " << binding->slot_count_
        << "); one declaration has one slot count";

    if (explicit_space.has_value()) {
      auto [it, inserted] = spaces_.emplace(base.get(), *explicit_space);
      CHECK_SPAN(inserted || it->second == *explicit_space, var->span_)
          << "Tiles bound to the declared allocation '" << base->name_hint_
          << "' must all live in the same memory space, but '" << var->name_hint_ << "' is "
          << MemorySpaceToString(*explicit_space) << " while the allocation is already "
          << MemorySpaceToString(it->second);
      alloc.space = explicit_space;
    }

    if (binding->scope_ == MemRefScope::kGroup) {
      alloc.scope = MemRefScope::kGroup;
    }

    if (binding->slot_bytes_ > 0) {
      CHECK_SPAN(alloc.slot_bytes == 0 || alloc.slot_bytes == binding->slot_bytes_, var->span_)
          << "References to the declared allocation '" << base->name_hint_ << "' disagree on slot_bytes ("
          << alloc.slot_bytes << " vs " << binding->slot_bytes_
          << "); one declaration has one fixed slot capacity";
      alloc.slot_bytes = binding->slot_bytes_;
    }

    uint64_t required = *size;
    if (auto const_offset = As<ConstInt>(binding->byte_offset_)) {
      CHECK_SPAN(const_offset->value_ >= 0, var->span_)
          << "Tile '" << var->name_hint_ << "' bound to the declared allocation '" << base->name_hint_
          << "' has a negative byte offset " << const_offset->value_;
      const uint64_t sub_offset = static_cast<uint64_t>(const_offset->value_);
      CHECK_SPAN(sub_offset <= std::numeric_limits<uint64_t>::max() - *size, var->span_)
          << "Tile '" << var->name_hint_ << "' offset " << sub_offset << " plus size " << *size
          << " overflows 64-bit bytes for declared allocation '" << base->name_hint_ << "'";
      // A legacy declaration may acquire Group scope only after both
      // functions are collected. Keep the first invalid offset for that check.
      if (IsCrossCoreShareableSpace(space) && sub_offset % CrossCoreSlotAlignment(*policy_, space) != 0 &&
          !alloc.misaligned_view) {
        alloc.misaligned_view = var;
      }
      required = sub_offset + *size;
    }
    alloc.max_raw_slot_bytes = std::max(alloc.max_raw_slot_bytes, required);
    if (alloc.slot_bytes > 0) {
      CHECK_SPAN(alloc.max_raw_slot_bytes <= alloc.slot_bytes, var->span_)
          << "Tile '" << var->name_hint_ << "' (offset + size = " << alloc.max_raw_slot_bytes
          << " bytes) exceeds declared slot_bytes (" << alloc.slot_bytes << " bytes) for allocation '"
          << base->name_hint_ << "'";
    }

    // One slot must hold the largest tile bound to ANY slot: the slots are
    // uniform, so a per-slot size would make the stride inconsistent.
    if (binding->slot_count_ > 1 && (space == MemorySpace::Left || space == MemorySpace::Right ||
                                     space == MemorySpace::Acc || space == MemorySpace::Bias)) {
      auto alignment = policy_->AlignAddress(1, space);
      // Collection precedes alias resolution, so an unbound MX-FP8 operand
      // may alias any eligible allocation. Conservatively align those slots
      // as well: slot_size is the stride, and every slot must start at 1024 B.
      if ((space == MemorySpace::Left || space == MemorySpace::Right) && IsMxFp8DataType(tile_type->dtype_) &&
          (has_unbound_mx_fp8_ || mx_fp8_bases_.count(base.get()))) {
        alignment = std::max(alignment, kMxFp8OperandAlignment);
      }
      alloc.slot_alignment = std::max(alloc.slot_alignment, alignment);
    }
    // Only bump explicit kGroup declarations here; unmatched kLocal unowned
    // allocations in standalone kernels stay untouched, and legacy Group-linked
    // pairs are aligned during Phase B unification.
    if (alloc.scope == MemRefScope::kGroup && alloc.space.has_value() &&
        IsCrossCoreShareableSpace(*alloc.space)) {
      alloc.slot_alignment = std::max(alloc.slot_alignment, CrossCoreSlotAlignment(*policy_, *alloc.space));
    }
    const uint64_t slot_base = alloc.slot_bytes > 0 ? alloc.slot_bytes : alloc.max_raw_slot_bytes;
    alloc.slot_size = AlignUp(slot_base, alloc.slot_alignment, var->span_);
  }

  const backend::Backend* backend_ = nullptr;
  const VectorCastAlignment& align_vectors_;
  MemoryAllocatorPolicyPtr policy_;
  bool has_unbound_mx_fp8_ = false;
  std::set<const Var*> mx_fp8_bases_;
  std::map<const Var*, MemorySpace> spaces_;
};

// Mutator to initialize MemRef for variables
class InitMemRefMutator : public IRMutator {
 public:
  InitMemRefMutator(const DeclaredAllocMap& declared_allocs, const backend::Backend* target,
                    FunctionType func_type, ProgramPtr program, const VectorCastAlignment& align_vectors)
      : declared_allocs_(declared_allocs),
        backend_(target),
        cross_core_spec_(target ? target->GetExtension<backend::AscendCrossCoreSpec>() : nullptr),
        func_type_(func_type),
        program_(std::move(program)),
        align_vectors_(align_vectors) {}

  TypePtr RemapReturnType(const TypePtr& type) { return RemapTypeViaVisitor(type); }

  /// The MemRef a user binding asks for, sized to the slot it selects.
  /// Returns nullopt when `type` carries no binding.
  std::optional<MemRefPtr> UserBoundMemRef(const TypePtr& type) const {
    if (declared_allocs_.empty()) return std::nullopt;
    auto binding = GetDeclaredAlloc(type);
    if (!binding) return std::nullopt;
    auto it = declared_allocs_.find(binding->base_.get());
    if (it == declared_allocs_.end()) return std::nullopt;
    // Every bound tile gets the SAME base Ptr — that shared identity is what
    // makes them share storage — and the slot index becomes the byte offset:
    // `index * slot_size`. A constant index folds here, so a single-slot or
    // constant-slot declaration keeps the ConstInt offset every downstream pass
    // already expects. A runtime index survives as an expression that
    // AllocateMemoryAddr adds the base address to and codegen lowers into the
    // tile's address assignment.
    //
    // Size is ONE SLOT, not the whole allocation: `size_` is the extent of the
    // region this MemRef denotes, and `[offset, offset + size_)` is the range
    // `MayAlias` intersects and the address verifier bounds-checks. Sizing a slot
    // to the whole set would make slot 1 of two span `[S, 3S)` — overrunning the
    // allocation for the verifier, and overlapping slot 0 for MayAlias, which
    // would report the ping-pong's two halves as aliasing. The allocation itself
    // is sized to the full set separately, where the alloc statement is built.
    //
    // The slot geometry rides along on the resolved MemRef. Resolving the index
    // into an offset answers *where* the slot lands; it does not stop the MemRef
    // from being slot k of an N-slot allocation, and that is what lets PTO codegen
    // emit `pto.alloc_multi_tile` / `pto.multi_tile_get` instead of N unrelated
    // allocs. `is_pinned_` still clears here: the declaration is resolved, and the
    // flag is what confines MemRef rebuilds to the pre-InitMemRef window.
    uint64_t resolved_size = it->second.slot_size;
    if (auto sub_off = As<ConstInt>(binding->byte_offset_); sub_off && sub_off->value_ > 0) {
      const uint64_t offset_bytes = static_cast<uint64_t>(sub_off->value_);
      INTERNAL_CHECK_SPAN(offset_bytes <= resolved_size, binding->span_)
          << "Internal error: declared allocation sub-offset " << offset_bytes
          << " exceeds resolved slot size " << resolved_size;
      resolved_size -= offset_bytes;
    }
    return std::make_shared<MemRef>(binding->base_, SlotByteOffset(*binding, it->second), resolved_size,
                                    Span::unknown(), /*is_pinned=*/false, binding->slot_count_,
                                    binding->slot_index_, binding->declared_space_, it->second.scope,
                                    it->second.slot_bytes);
  }

  /// The byte offset a declaration's slot index denotes, folded when constant.
  ///
  /// Returns `binding`'s own offset untouched for an unsubscripted declaration —
  /// there is no slot arithmetic to do, and slot 0 of a 1-slot allocation is the
  /// allocation itself. For a subscripted binding with a non-zero sub-offset
  /// within the slot, preserves the sub-offset on top of `slot_index * slot_size`.
  static ExprPtr SlotByteOffset(const MemRef& binding, const DeclaredAlloc& alloc) {
    if (!binding.slot_index_.has_value() || !*binding.slot_index_) return binding.byte_offset_;
    const ExprPtr& slot_index = *binding.slot_index_;
    const auto& span = binding.span_;
    ExprPtr slot_offset;
    if (auto const_index = transform_utils::EvalConstInt(slot_index)) {
      CHECK_SPAN(*const_index >= 0, span)
          << "Slot index for declared allocation must be non-negative, got " << *const_index;
      const uint64_t idx = static_cast<uint64_t>(*const_index);
      CHECK_SPAN(idx < alloc.slot_count, span)
          << "Slot index " << idx << " is out of range for declared allocation '" << alloc.base_name
          << "' with " << alloc.slot_count << " slot(s)";
      CHECK_SPAN(alloc.slot_size == 0 ||
                     idx <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / alloc.slot_size,
                 span)
          << "Slot byte offset overflows int64 (" << idx << " * " << alloc.slot_size << ")";
      slot_offset =
          std::make_shared<ConstInt>(static_cast<int64_t>(idx * alloc.slot_size), DataType::INT64, span);
    } else {
      // INDEX for the runtime product: the index comes from loop variables, which are
      // INDEX-typed, and the existing dynamic-offset expressions (tile.slice views)
      // are built the same way. Codegen widens to the i64 the PTOAS `alloc_tile` addr
      // operand wants when it lowers the address.
      auto stride = std::make_shared<ConstInt>(static_cast<int64_t>(alloc.slot_size), DataType::INDEX, span);
      slot_offset = std::make_shared<Mul>(slot_index, stride, DataType::INDEX, span);
    }
    if (auto sub_off = As<ConstInt>(binding.byte_offset_); sub_off && sub_off->value_ == 0) {
      return slot_offset;
    }
    if (auto const_slot_off = As<ConstInt>(slot_offset)) {
      if (auto const_sub_off = As<ConstInt>(binding.byte_offset_)) {
        int64_t sum = 0;
        CHECK_SPAN(!__builtin_add_overflow(const_slot_off->value_, const_sub_off->value_, &sum), span)
            << "Slot byte offset plus sub-offset overflows int64 (" << const_slot_off->value_ << " + "
            << const_sub_off->value_ << ")";
        return std::make_shared<ConstInt>(sum, DataType::INT64, span);
      }
    }
    return AddByteOffsets(slot_offset, binding.byte_offset_);
  }

  // Resolve memory space from TileType::memory_space_ field (set by InferTileMemorySpace),
  // falling back to DDR when default_to_ddr is true.
  [[nodiscard]] static std::optional<MemorySpace> ResolveTileMemorySpace(const TypePtr& type,
                                                                         bool default_to_ddr = false) {
    if (auto tile_type = std::dynamic_pointer_cast<const TileType>(type)) {
      if (tile_type->memory_space_.has_value()) {
        return tile_type->memory_space_;
      }
    }

    if (default_to_ddr) {
      return MemorySpace::DDR;
    }
    return std::nullopt;
  }

  // Calculate allocation size and create MemRef with the given memory space.
  std::optional<MemRefPtr> CreateMemRef(const ShapedTypePtr& type, const VarPtr& var,
                                        std::optional<MemorySpace> memory_space) {
    const std::string var_name = var ? var->name_hint_ : "<anonymous>";
    const Span& err_span = var ? var->span_ : Span::unknown();
    INTERNAL_CHECK_SPAN(memory_space.has_value(), err_span)
        << "Internal error: memory_space must be resolved before CreateMemRef";

    if (As<TileType>(type)) {
      for (size_t i = 0; i < type->shape_.size(); ++i) {
        auto const_dim = As<ConstInt>(type->shape_[i]);
        INTERNAL_CHECK_SPAN(const_dim, err_span)
            << "InitMemRef requires static shape for variable '" << var_name << "', but shape element " << i
            << " is dynamic. Fix the upstream op to keep TileType.shape static and put runtime "
               "extent in TileView.valid_shape instead.";
        INTERNAL_CHECK_SPAN(const_dim->value_ > 0, err_span)
            << "InitMemRef requires positive shape for variable '" << var_name << "', but shape element " << i
            << " is " << const_dim->value_;
      }
    }

    auto static_size = utils::StaticPhysicalAllocationBytes(type, *memory_space, backend_);
    INTERNAL_CHECK_SPAN(!As<TileType>(type) || static_size.has_value(), err_span)
        << "InitMemRef cannot represent the physical allocation size for static tile variable '" << var_name
        << "' without overflowing 64-bit bytes";
    if (const auto tensor = AsTensorTypeLike(type); tensor && tensor->tensor_view_) {
      const auto& view = *tensor->tensor_view_;
      if (!view.stride.empty() && (view.layout == TensorLayout::ND || view.layout == TensorLayout::DN)) {
        static_size = StaticTensorViewSpanBytes(tensor, tensor->shape_);
      }
    }
    const uint64_t size_bytes = static_size.value_or(0);

    auto base =
        std::make_shared<Var>(BuildBasePtrName(*memory_space, next_id_++), GetPtrType(), Span::unknown());
    return std::make_shared<MemRef>(base, static_cast<int64_t>(0), size_bytes);
  }

  std::optional<MemorySpace> ExtractMemorySpaceFromType(const TypePtr& type) {
    auto shaped_type = std::dynamic_pointer_cast<const ShapedType>(type);
    if (!shaped_type) {
      return std::nullopt;
    }
    return shaped_type->GetMemorySpace();
  }

  static StmtPtr BindTileStorage(const VarPtr& var, ExprPtr value, const Span& span) {
    const auto tile = As<TileType>(var->GetType());
    const auto call = As<Call>(value);
    if (tile && call && tile_view_semantics::DenseVectorPitch(*tile)) {
      // Calls describe the computed shape. Only the binding owns a slot, which
      // MemoryReuse can later relocate or coalesce with another variable.
      const auto result = std::make_shared<TileType>(tile->shape_, tile->dtype_, std::nullopt,
                                                     tile->tile_view_, tile->GetMemorySpace());
      value =
          std::make_shared<Call>(call->op_, call->args_, call->kwargs_, call->attrs_, result, call->span_);
    }
    return std::make_shared<AssignStmt>(var, value, span);
  }

  // Process IterArg variable (inherits MemRef from initValue)
  VarPtr ProcessIterArg(const VarPtr& old_var) {
    auto iter_arg = std::static_pointer_cast<const IterArg>(old_var);

    // Visit initValue to get its updated MemRef
    auto new_init = VisitExpr(iter_arg->initValue_);

    // Extract MemRef from initValue and create new type
    auto memref = GetTypeMemRef(new_init->GetType());
    auto old_var_expr = std::static_pointer_cast<const Expr>(old_var);
    auto source_memory_space = ExtractMemorySpaceFromType(new_init->GetType());
    TypePtr new_type = CloneTypeWithMemRefAndRemapExprs(
        WithVectorPitch(old_var_expr->GetType(), align_vectors_, memref ? (*memref)->size_ : 0), memref,
        [this](const ExprPtr& expr) { return VisitExpr(expr); }, source_memory_space);

    auto result = std::make_shared<IterArg>(iter_arg->name_hint_, new_type, new_init, iter_arg->span_);
    borrowed_.BindAlias(result, new_init);
    tuple_results_.Copy(result, new_init);
    return result;
  }

  // Process normal Var variable (creates new MemRef based on usage)
  VarPtr ProcessNormalVar(const VarPtr& var) {
    auto var_expr = std::static_pointer_cast<const Expr>(var);
    TypePtr new_type = WithVectorPitch(var_expr->GetType(), align_vectors_);

    // ArrayType lives on the on-core scalar register file / C stack and never
    // needs a runtime MemRef — codegen lowers it to a stack array directly.
    // Leave the var untouched so the original ArrayType (no memref_) propagates.
    if (std::dynamic_pointer_cast<const ArrayType>(var_expr->GetType())) {
      return var;
    }

    if (auto shaped_type = std::dynamic_pointer_cast<const ShapedType>(new_type)) {
      // A tile must already have its space: InitMemRef declares
      // IRProperty::TileMemoryInferred as required, so an unset one here means
      // InferTileMemorySpace did not cover this function. Defaulting it to DDR
      // instead produced a "tile" in global memory that later reads as a real
      // placement -- a vector op with a DDR operand, and a memory planner
      // packing every such tile at offset 0. Fail with the tile's name rather
      // than let that travel. Non-tile ShapedTypes (tensors) keep the DDR
      // default, which is their correct home.
      if (auto tile_type = std::dynamic_pointer_cast<const TileType>(var_expr->GetType())) {
        if (IsInCoreType(func_type_)) {
          // A device tile with no space after pass 20 is a compiler bug:
          // InferTileMemorySpace covers every IsInCoreType function and is
          // declared to produce TileMemoryInferred.
          INTERNAL_CHECK_SPAN(tile_type->memory_space_.has_value(), var->span_)
              << "Internal error: tile '" << var->name_hint_
              << "' reached InitMemRef with no memory space; InferTileMemorySpace must place every "
                 "tile in a device function before this pass runs";
        } else {
          // Outside a device function there is no on-chip buffer for a tile to
          // live in, so no space can be inferred and none should be defaulted
          // -- the old DDR fallback produced a "tile" in global memory that
          // later read as a real placement. This is an authoring error, not a
          // compiler bug: tile ops belong in a device function.
          CHECK_SPAN(tile_type->memory_space_.has_value(), var->span_)
              << "The tile '" << var->name_hint_ << "' lives in a " << FunctionTypeToString(func_type_)
              << " function, which has no on-chip memory to place it in. Tiles are on-chip "
                 "hardware state, so tile ops belong in a device function -- move this code into "
                 "an InCore function, or into a pl.scope() the outliner turns into one.";
        }
      }
      // Resolve memory space once, pass to both CreateMemRef and CloneType
      auto memory_space = ResolveTileMemorySpace(var_expr->GetType(), /*default_to_ddr=*/true);
      // A declared allocation wins over a fresh one: the whole point is
      // that this tile lands in the buffer the kernel author named.
      auto memref = UserBoundMemRef(var_expr->GetType());
      if (!memref.has_value()) memref = CreateMemRef(shaped_type, var, memory_space);
      new_type = CloneTypeWithMemRefAndRemapExprs(
          new_type, memref, [this](const ExprPtr& expr) { return VisitExpr(expr); }, memory_space);
    } else {
      // Non-shaped types (e.g. ScalarType for dynamic-shape dimensions like M, N)
      // don't need MemRef initialization — return the original Var to preserve
      // pointer identity across all type annotations that reference it.
      return var;
    }

    return std::make_shared<Var>(var->name_hint_, new_type, var->span_);
  }

  // Create a new Var with MemRef initialized
  VarPtr GetNewVar(const VarPtr& old_var) {
    // Check cache first to prevent infinite recursion
    auto it = var_map_.find(old_var);
    if (it != var_map_.end()) {
      return it->second;
    }

    // Dispatch based on variable type
    VarPtr new_var;
    if (std::dynamic_pointer_cast<const IterArg>(old_var)) {
      new_var = ProcessIterArg(old_var);
    } else {
      new_var = ProcessNormalVar(old_var);
    }

    var_map_[old_var] = new_var;
    return new_var;
  }

  ExprPtr VisitExpr_(const VarPtr& op) override {
    return std::static_pointer_cast<const Expr>(GetNewVar(op));
  }

  ExprPtr VisitExpr_(const IterArgPtr& op) override {
    // IterArg extends Var, so cast to VarPtr for processing
    auto var_ptr = std::static_pointer_cast<const Var>(op);
    return std::static_pointer_cast<const Expr>(GetNewVar(var_ptr));
  }

  /// Validate a declaration against the storage an alias actually inherits.
  /// Type deduction and SSA can carry the source's pinned declaration onto an
  /// unannotated result (notably gather_row). Its presence alone is therefore
  /// not a request for another buffer. Resolve it to a byte address before
  /// comparing: base identity alone would also accept a different slot, while
  /// MemRef pointer equality would reject independently rebuilt equal indices.
  void CheckAliasBinding(const AssignStmtPtr& op, const MemRefPtr& inherited) const {
    auto requested = UserBoundMemRef(op->var_->GetType());
    if (!requested) return;
    CHECK_SPAN(inherited && CompareBaseAddress(*requested, inherited) == AddressRelation::kSame,
               op->var_->span_)
        << "Tile '" << op->var_->name_hint_
        << "' lands in its source tile's allocation, but its binding selects a different or "
           "unproven address. Bind the source tile instead.";
  }

  /**
   * @brief Create a view MemRef from a source expression for the LHS variable of an assignment.
   *
   * Creates a NEW MemRef with the same base_ Ptr as the source's MemRef,
   * accumulated byte offset, and computed size from the output shape.
   * Returns nullptr if the source has no MemRef.
   */
  StmtPtr ShareMemRefFrom(const ExprPtr& source, const AssignStmtPtr& op, const ExprPtr& new_value) {
    auto parent_memref_opt = GetTypeMemRef(source->GetType());
    if (!parent_memref_opt.has_value()) {
      CheckAliasBinding(op, nullptr);
      return nullptr;
    }
    const auto& parent_memref = *parent_memref_opt;

    // A nested slice can narrow a strided window's byte envelope back to its
    // dense size without removing the parent's row gaps. Preserve that fact
    // through every storage-sharing view instead of inferring it at codegen
    // from only the final MemRef size.
    //
    // A declared/shared slot may legitimately reserve more bytes than a single
    // dense tile bound into it (e.g. from a larger peer tile or explicit
    // slot_bytes), so slot capacity alone does not imply row gaps; strided
    // slices over declared slots are marked when their slice view is created.
    bool non_dense_source = non_dense_view_memrefs_.count(parent_memref) != 0;
    if (auto parent_tile = As<TileType>(source->GetType())) {
      const auto dense_bytes = utils::StaticPhysicalAllocationBytes(parent_tile, MemorySpace::Vec, backend_);
      const bool from_declared_slot =
          parent_memref->base_ && declared_allocs_.count(parent_memref->base_.get()) != 0;
      non_dense_source =
          non_dense_source || !dense_bytes || (!from_declared_slot && *dense_bytes != parent_memref->size_);
    }
    if (auto call = As<Call>(new_value); call && IsOp(call, "tile.reinterpret_view")) {
      auto source_tile = As<TileType>(source->GetType());
      auto result_tile = As<TileType>(op->var_->GetType());
      const bool fp4_alias = (source_tile && source_tile->dtype_.IsPackedFp4()) ||
                             (result_tile && result_tile->dtype_.IsPackedFp4());
      // A reverse packed-to-byte alias drops the same pitch/offset metadata as
      // byte-to-packed, so neither direction can hide a strided ancestor.
      CHECK_SPAN(!fp4_alias || (!non_dense_source && As<ConstInt>(parent_memref->byte_offset_)), call->span_)
          << "FP4E2M1X2 UB alias requires a contiguous byte-carrier tile with a static UB offset; "
             "unsupported slice provenance survives nested slices, aliases and reshapes. Slice the "
             "GM tensor and load the window instead";
    }

    // Compute additional byte offset from the view op (if applicable)
    ExprPtr additional_offset = MakeZeroByteOffset();
    if (auto call = As<Call>(new_value)) {
      additional_offset = ComputeViewByteOffset(call, source->GetType());
    }

    auto source_ms = ExtractMemorySpaceFromType(source->GetType());

    // Keep ordinary aliases/reshapes at the parent's physical range. A slice
    // narrows that range to the packed parent-layout envelope it can touch.
    // Crucially, this is a VIEW span, not a fresh allocation footprint: an Acc
    // slice beginning at row 16 of a 32-row INT32 allocation must end at the
    // root boundary, not acquire another 32 rows of L0C padding. The envelope
    // is measured in the same layout model as the byte offset just computed —
    // physical strides for rectangular GM slices, NZ boxes for eligible
    // accumulator windows, and row-major elements for packed slices.
    bool view_non_dense = non_dense_source;
    auto view_type = op->var_->GetType();
    uint64_t view_size = parent_memref->size_;  // default: same size as parent
    if (auto call = As<Call>(new_value)) {
      auto parent_shaped = std::dynamic_pointer_cast<const ShapedType>(source->GetType());
      auto out_shaped = std::dynamic_pointer_cast<const ShapedType>(op->var_->GetType());
      if (IsWindowTensorView(call)) {
        auto tensor = AsTensorTypeLike(op->var_->GetType());
        view_size = StaticTensorViewSpanBytes(tensor, tensor->shape_).value_or(0);
      } else if (auto slice_span = StaticSliceViewSpanBytes(call, parent_shaped, out_shaped)) {
        view_size = *slice_span;
        if (auto out_tile = As<TileType>(view_type)) {
          const auto out_dense = utils::StaticPhysicalAllocationBytes(out_tile, MemorySpace::Vec, backend_);
          if (!out_dense || *out_dense != *slice_span) {
            view_non_dense = true;
          }
        }
        if (align_vectors_.enabled && !non_dense_source &&
            IsDenseVectorPrefix(call, parent_shaped, additional_offset)) {
          // Borrow only the bounded aligned prefix. Other views keep the exact touched envelope.
          const auto pitched = WithVectorPitch(view_type, align_vectors_, parent_memref->size_);
          if (pitched != view_type) {
            view_type = pitched;
            view_size =
                utils::StaticPhysicalAllocationBytes(As<TileType>(pitched), MemorySpace::Vec, backend_)
                    .value_or(view_size);
          }
        }
      } else if (IsOp(call, "tile.slice")) {
        view_non_dense = true;
      }
    }

    // Full aliases share the exact MemRef; subviews retain the source's slots
    // while narrowing the window. Later reanchoring uses the same construction.
    MemRefPtr view_memref = MakeAliasingMemRef(parent_memref, additional_offset, view_size, op->span_);
    if (view_non_dense && !non_dense_source && view_memref == parent_memref) {
      // Keep non-dense taint scoped to this view instead of poisoning a dense
      // parent MemRef that may still be shared with sibling views.
      view_memref = std::make_shared<MemRef>(
          parent_memref->base_, AddByteOffsets(parent_memref->byte_offset_, additional_offset), view_size,
          op->span_, parent_memref->is_pinned_, parent_memref->slot_count_, parent_memref->slot_index_,
          parent_memref->declared_space_, parent_memref->scope_, parent_memref->slot_bytes_);
    }
    CheckAliasBinding(op, view_memref);
    if (view_non_dense) non_dense_view_memrefs_.insert(view_memref);

    std::optional<MemRefPtr> view_opt = view_memref;
    // A full dense alias can describe the same block. A sliced rectangular
    // parent keeps its original pitch and bounds until it is materialized.
    if (!non_dense_source && view_size == parent_memref->size_) {
      view_type = WithVectorPitch(view_type, align_vectors_, view_size);
    }
    TypePtr new_type = CloneTypeWithMemRefAndRemapExprs(
        view_type, view_opt, [this](const ExprPtr& e) { return VisitExpr(e); }, source_ms);
    VarPtr new_var = std::make_shared<Var>(op->var_->name_hint_, new_type, op->var_->span_);
    var_map_[op->var_] = new_var;
    return BindTileStorage(new_var, new_value, op->span_);
  }

  // Rebuild an AssignStmt whose LHS tile var keeps its TileType + memory_space but
  // carries no MemRef. Used for tiles that own no general-pool buffer: cross-core
  // tpop results and their physical writebacks / zero-copy views (codegen lowers views to
  // pto.treshape over the source rather than a fresh alloc_tile).
  StmtPtr MakeMemRefLessAssign(const AssignStmtPtr& op, const ExprPtr& new_value, const Var* root) {
    // A FIFO slot has no statically provable allocation address.
    CheckAliasBinding(op, nullptr);
    auto var_expr = std::static_pointer_cast<const Expr>(op->var_);
    if (auto tile_type = std::dynamic_pointer_cast<const TileType>(var_expr->GetType())) {
      for (size_t i = 0; i < tile_type->shape_.size(); ++i) {
        INTERNAL_CHECK_SPAN(As<ConstInt>(tile_type->shape_[i]), op->var_->span_)
            << "InitMemRef requires static shape for variable '" << op->var_->name_hint_
            << "', but shape element " << i
            << " is dynamic. Fix the upstream op to keep TileType.shape static and put runtime "
               "extent in TileView.valid_shape instead.";
      }
    }
    TypePtr new_type = CloneTypeWithMemRefAndRemapExprs(
        var_expr->GetType(), std::nullopt, [this](const ExprPtr& expr) { return VisitExpr(expr); },
        ResolveTileMemorySpace(var_expr->GetType()));
    auto new_var = std::make_shared<Var>(op->var_->name_hint_, new_type, op->var_->span_);
    var_map_[op->var_] = new_var;
    borrowed_.Bind(new_var, root);
    return BindTileStorage(new_var, new_value, op->span_);
  }

  // A projected alias keeps the operand's complete view, including borrowed FIFO storage.
  StmtPtr BindAliasedResult(const TupleResultStorage::Storage& storage, const AssignStmtPtr& op,
                            const ExprPtr& value) {
    CheckAliasBinding(op, GetTypeMemRef(storage.type).value_or(nullptr));
    auto var = std::make_shared<Var>(op->var_->name_hint_, storage.type, op->var_->span_);
    borrowed_.Bind(var, storage.root);
    var_map_[op->var_] = var;
    return std::make_shared<AssignStmt>(var, value, op->span_, op->leading_comments_);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    // First visit the value (RHS)
    auto new_value = VisitExpr(op->value_);

    if (auto call = As<Call>(new_value)) {
      if (IsOp(call, "tile.bind_reserved_mat") && call->args_.size() == 3) {
        const auto tile = As<TileType>(call->GetType());
        const auto size = utils::StaticPhysicalAllocationBytes(tile, MemorySpace::Mat, backend_);
        CHECK_SPAN(size && *size, call->span_) << "Invalid reserved Mat storage size";
        auto window = reserved_.Window(call, *size);
        CheckAliasBinding(op, window);
        auto type = CloneTypeWithMemRef(tile, window, MemorySpace::Mat);
        auto result = std::make_shared<Var>(op->var_->name_hint_, type, op->var_->span_);
        var_map_[op->var_] = result;
        return BindTileStorage(result, new_value, op->span_);
      }
      if (IsOp(call, "tile.assemble") && cross_core_spec_ &&
          cross_core_spec_->rejects_l1_fifo_tile_assemble &&
          ResolveTileMemorySpace(call->args_[0]->GetType()) == MemorySpace::Mat &&
          ResolveTileMemorySpace(call->args_[1]->GetType()) == MemorySpace::Mat) {
        const auto* source = borrowed_.Find(call->args_[1]);
        CHECK_SPAN(!source || source == borrowed_.Find(call->args_[0]), call->span_)
            << "A2/A3 cannot assemble an L1 Tile FIFO result into another L1 tile. Initialize the pipe "
               "with gm_slot_tensor, pop a GM entry with tpop_gm_entry_from_aiv, and use tile.gather_row";
      }
      auto helper = ResolveVFCall(call, program_);
      auto aliases = helper ? VFReturnedArguments(helper, call) : TupleResultAliasOperands(call);
      if (helper || !aliases.empty()) {
        // Replace aliased result types with the actual operand views. Fresh fields
        // such as a transfer event retain the result type deduced by the operator.
        auto tuple = As<TupleType>(call->GetType());
        std::vector<TypePtr> types;
        types.reserve(aliases.size());
        for (size_t i = 0; i < aliases.size(); ++i) {
          types.push_back(aliases[i] ? aliases[i]->GetType() : tuple->types_[i]);
        }
        TypePtr type = types.size() == 1 ? types[0] : std::make_shared<TupleType>(types);
        auto value =
            std::make_shared<Call>(call->op_, call->args_, call->kwargs_, call->attrs_, type, call->span_);
        if (aliases.size() == 1) return BindAliasedResult({type, borrowed_.Find(aliases[0])}, op, value);
        auto var = std::make_shared<Var>(op->var_->name_hint_, type, op->var_->span_);
        var_map_[op->var_] = var;
        tuple_results_.Record(var, aliases, borrowed_);
        return std::make_shared<AssignStmt>(var, value, op->span_, op->leading_comments_);
      }
    }
    if (tuple_results_.Find(new_value)) {
      auto var = std::make_shared<Var>(op->var_->name_hint_, new_value->GetType(), op->var_->span_);
      var_map_[op->var_] = var;
      tuple_results_.Copy(var, new_value);
      return std::make_shared<AssignStmt>(var, new_value, op->span_, op->leading_comments_);
    }
    if (auto storage = tuple_results_.Project(new_value)) return BindAliasedResult(*storage, op, new_value);

    if (const auto call = As<Call>(new_value);
        call && AsTensorTypeLike(op->var_->GetType()) &&
        (op_predicates::IsTPop(call) || IsOp(call, "system.talloc_to_aic") ||
         IsOp(call, "system.talloc_to_aiv"))) {
      // The GM descriptor acquires its address at runtime. No DDR allocation or
      // tile-memory plan may give it an independent backing allocation.
      return MakeMemRefLessAssign(op, new_value, op->var_.get());
    }

    // FIFO storage is provided by the pipe. Follow physical aliases before
    // allocating a Tile, including writebacks with a fresh SSA result.
    if (As<TileType>(op->var_->GetType())) {
      if (auto root = borrowed_.Definition(op->var_, new_value)) {
        return MakeMemRefLessAssign(op, new_value, root);
      }
    }

    if (auto call = As<Call>(op->value_)) {
      LOG_DEBUG << "Processing AssignStmt for " << op->var_->name_hint_ << " with call to "
                << call->op_->name_;

      // Handle view operations: output should share MemRef with input tile.
      // A pure metadata view (slice/reshape/...) inherits its input's buffer.  A
      // permuting inherit-input op — tile.transpose — must NOT: pto.ttrans is
      // not in-place safe (the unaligned scalar path writes dst directly from
      // src), so the transpose output always gets a fresh buffer.  Both halves
      // of that statement are `IsBufferAliasingViewOp`, which is
      // `OutputMemoryInheritsInput() && IsInplaceSafe()` — it excludes transpose
      // without naming it, and will exclude any future inherit-input op
      // registered `not_inplace_safe()`.
      if (op_predicates::IsBufferAliasingViewOp(call->op_->name_) && !call->args_.empty()) {
        LOG_DEBUG << "Detected view operation: " << call->op_->name_;
        // Get the input tile (first argument) after mutation
        auto new_call = std::dynamic_pointer_cast<const Call>(new_value);
        if (new_call && !new_call->args_.empty()) {
          auto result = ShareMemRefFrom(new_call->args_[0], op, new_value);
          if (result) {
            LOG_DEBUG << "Sharing MemRef from input tile to " << op->var_->name_hint_;
            return result;
          }
          LOG_DEBUG << "Input tile has no MemRef yet";
        }
      }

      // An InCore scalar write returns the destination descriptor at the same
      // GM origin. Elsewhere, use explicit storage reuse: host collectives
      // acquire their physical storage later in LowerHostTensorCollectives.
      const auto reuse_arg_idx = IsInCoreType(func_type_) && IsOp(call, "tensor.write")
                                     ? ResultAliasedArgIndex(call)
                                     : op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
      if (reuse_arg_idx.has_value()) {
        auto new_call = std::dynamic_pointer_cast<const Call>(new_value);
        if (new_call && *reuse_arg_idx < new_call->args_.size()) {
          auto result = ShareMemRefFrom(new_call->args_[*reuse_arg_idx], op, new_value);
          if (result) {
            LOG_DEBUG << "Reusing MemRef from input arg " << *reuse_arg_idx << " for "
                      << op->var_->name_hint_;
            return result;
          }
        }
      }
    }

    // Plain tile and InCore GM tensor aliases share the source MemRef.
    // Without this, the alias gets a fresh MemRef that is never written to,
    // breaking IfStmt return_vars that inherit the alias's empty MemRef.
    if (auto value_var = AsVarLike(new_value)) {
      if (As<TileType>(op->var_->GetType()) ||
          (IsInCoreType(func_type_) && AsTensorTypeLike(op->var_->GetType()))) {
        auto result = ShareMemRefFrom(value_var, op, new_value);
        if (result) return result;
      }
    }

    // Default case: visit the variable normally
    auto new_var = GetNewVar(op->var_);
    reserved_.Track(new_var, new_value, program_);
    borrowed_.TrackAddress(new_var, new_value);
    return BindTileStorage(new_var, new_value, op->span_);
  }

  StmtPtr VisitStmt_(const SimtLaunchStmtPtr& op) override {
    auto launch = MutableCopy(op);
    for (auto& dim : launch->block_dims_) dim = VisitExpr(dim);
    for (auto& arg : launch->args_) arg = VisitExpr(arg);
    for (size_t i = 0; i < launch->results_.size(); ++i) {
      // MaterializeSimtOutputs has already selected (and initialized) the
      // writable Tile storage. GM results are reference updates. Neither kind
      // allocates another buffer at the result definition.
      const auto& argument = launch->args_[launch->result_param_indices_[i]];
      auto result =
          std::make_shared<Var>(op->results_[i]->name_hint_, argument->GetType(), op->results_[i]->span_);
      borrowed_.BindAlias(result, argument);
      var_map_[op->results_[i]] = result;
      launch->results_[i] = std::move(result);
    }
    return launch;
  }

  StmtPtr VisitStmt_(const ForStmtPtr& op) override {
    // Manual traversal of ForStmt fields to ensure correct MemRef assignment:
    // - iter_args inherit MemRef from initValue (via ProcessIterArg)
    // - return_vars share MemRef with corresponding yield values

    // Step 1: Visit loop bounds and loop_var
    auto new_loop_var_expr = VisitExpr(op->loop_var_);
    auto new_loop_var = As<Var>(new_loop_var_expr);
    INTERNAL_CHECK_SPAN(new_loop_var, op->span_)
        << "Internal error: ForStmt loop_var is not a Var after mutation";
    auto new_start = VisitExpr(op->start_);
    auto new_stop = VisitExpr(op->stop_);
    auto new_step = VisitExpr(op->step_);

    // Step 2: Process iter_args (inherits MemRef from initValue via ProcessIterArg)
    std::vector<IterArgPtr> new_iter_args;
    new_iter_args.reserve(op->iter_args_.size());
    for (const auto& ia : op->iter_args_) {
      auto new_ia_expr = VisitExpr(ia);
      auto new_ia =
          std::dynamic_pointer_cast<const IterArg>(std::static_pointer_cast<const IRNode>(new_ia_expr));
      INTERNAL_CHECK_SPAN(new_ia, op->span_)
          << "Internal error: ForStmt iter_arg is not an IterArg after mutation";
      new_iter_args.push_back(new_ia);
    }

    // Register old->new IterArg mappings so body references are substituted
    for (size_t i = 0; i < op->iter_args_.size(); ++i) {
      if (new_iter_args[i].get() != op->iter_args_[i].get()) {
        var_remap_[op->iter_args_[i].get()] = new_iter_args[i];
      }
    }

    // Step 3: Visit body
    auto new_body = VisitControlFlowBody(op->body_);

    // Clean up IterArg remappings
    for (const auto& old_iter_arg : op->iter_args_) {
      var_remap_.erase(old_iter_arg.get());
    }

    // Step 4: Visit return_vars
    std::vector<VarPtr> new_return_vars;
    new_return_vars.reserve(op->return_vars_.size());
    for (const auto& rv : op->return_vars_) {
      auto new_rv_expr = VisitExpr(rv);
      auto new_rv = As<Var>(new_rv_expr);
      INTERNAL_CHECK_SPAN(new_rv, op->span_)
          << "Internal error: ForStmt return_var is not a Var after mutation";
      new_return_vars.push_back(new_rv);
    }

    auto new_for = MutableCopy(op);
    new_for->loop_var_ = new_loop_var;
    new_for->start_ = new_start;
    new_for->stop_ = new_stop;
    new_for->step_ = new_step;
    new_for->iter_args_ = new_iter_args;
    new_for->body_ = new_body;
    new_for->return_vars_ = new_return_vars;
    reserved_.CheckLoop(new_iter_args, new_body);
    tuple_results_.JoinLoop(new_return_vars, new_iter_args, new_body);

    // Patch return_vars so each shares its iter_arg's MemRef (inherited from initValue).
    // This establishes the invariant that initValue/iter_arg/return_var all share the
    // same MemRef buffer — the loop accumulator lives in one place for the whole loop.
    // Any yield-vs-buffer mismatch is the concern of downstream passes.
    if (new_for->iter_args_.empty() || new_for->return_vars_.empty()) {
      return new_for;
    }

    auto get_iter_arg_var = [&](size_t i) -> VarPtr {
      if (i >= new_for->iter_args_.size()) return nullptr;
      return std::static_pointer_cast<const Var>(new_for->iter_args_[i]);
    };
    auto [patched, changed] =
        PatchReturnVarsFromYield(new_for->return_vars_, op->return_vars_, get_iter_arg_var);

    if (!changed) return new_for;

    new_for->return_vars_ = std::move(patched);
    return new_for;
  }

  StmtPtr VisitStmt_(const WhileStmtPtr& op) override {
    auto result = IRMutator::VisitStmt_(op);
    auto loop = As<WhileStmt>(result);
    if (!loop || loop->return_vars_.empty()) return result;
    reserved_.CheckLoop(loop->iter_args_, loop->body_);
    tuple_results_.JoinLoop(loop->return_vars_, loop->iter_args_, loop->body_);
    // Match the ForStmt invariant: the result is the carried storage even if
    // the loop executes zero times. A fresh return MemRef would lose both
    // alias identity and initialization established before the loop.
    auto get_iter_arg_var = [&](size_t i) -> VarPtr {
      return i < loop->iter_args_.size() ? loop->iter_args_[i] : nullptr;
    };
    auto [patched, changed] =
        PatchReturnVarsFromYield(loop->return_vars_, op->return_vars_, get_iter_arg_var);
    if (!changed) return result;
    auto patched_loop = MutableCopy(loop);
    patched_loop->return_vars_ = std::move(patched);
    return patched_loop;
  }

  StmtPtr VisitStmt_(const IfStmtPtr& op) override {
    auto result = IRMutator::VisitStmt_(op);
    auto new_if = As<IfStmt>(result);
    if (!new_if || new_if->return_vars_.empty()) return result;

    auto then_yield = new_if->then_body_;
    auto else_yield = new_if->else_body_;
    tuple_results_.JoinBranches(new_if);

    auto get_yield_var = [&](size_t i) -> VarPtr {
      reserved_.CheckJoin(then_yield->yield_values_[i], else_yield->yield_values_[i]);
      auto then_var = AsVarLike(then_yield->yield_values_[i]);
      auto else_var = AsVarLike(else_yield->yield_values_[i]);
      // A GM phi aliases its source descriptor only when both paths yield
      // that storage. PTO checks the corresponding descriptor SSA at emission.
      if (AsTensorTypeLike(new_if->return_vars_[i]->GetType()) &&
          (!then_var || !else_var ||
           GetTypeMemRef(then_var->GetType()) != GetTypeMemRef(else_var->GetType()))) {
        return nullptr;
      }
      auto var = then_var ? then_var : else_var;
      if (auto tile = var ? As<TileType>(var->GetType()) : nullptr; tile && !tile->memref_) {
        // Only a single borrowed slot can remain an alias after the join.
        // Distinct slots need the ordinary allocated phi and branch copies:
        // lifetime analysis cannot tie the selected handle to either slot.
        auto root = borrowed_.Find(then_var);
        if (!root || root != borrowed_.Find(else_var)) return nullptr;
        if (As<ScalarType>(root->GetType())) {
          const auto other = As<TileType>(else_var->GetType());
          CHECK_SPAN(other && tile->dtype_ == other->dtype_ &&
                         tile_view_semantics::ShapeExprListsEquivalent(tile->shape_, other->shape_) &&
                         tile_view_semantics::GetEffectiveTileView(*tile) ==
                             tile_view_semantics::GetEffectiveTileView(*other),
                     op->span_)
              << "Merging views of a reserved Mat requires compatible descriptors";
        }
      }
      return var;
    };
    auto [patched, changed] = PatchReturnVarsFromYield(new_if->return_vars_, op->return_vars_, get_yield_var);

    if (!changed) return result;

    auto patched_if = MutableCopy(new_if);
    patched_if->return_vars_ = std::move(patched);
    return patched_if;
  }

 private:
  // Share return storage with loop carries (For/While) or branch yield values (If).
  // get_yield_var(i) resolves the yield variable for the i-th return_var.
  using YieldVarResolver = std::function<VarPtr(size_t)>;
  std::pair<std::vector<VarPtr>, bool> PatchReturnVarsFromYield(const std::vector<VarPtr>& new_return_vars,
                                                                const std::vector<VarPtr>& old_return_vars,
                                                                const YieldVarResolver& get_yield_var) {
    bool changed = false;
    std::vector<VarPtr> patched;
    patched.reserve(new_return_vars.size());

    for (size_t i = 0; i < new_return_vars.size(); ++i) {
      auto yield_var = get_yield_var(i);
      auto source = yield_var ? std::dynamic_pointer_cast<const ShapedType>(yield_var->GetType()) : nullptr;
      const auto& result_type = new_return_vars[i]->GetType();
      const bool share =
          (As<TileType>(result_type) && yield_var && As<TileType>(yield_var->GetType())) ||
          (IsInCoreType(func_type_) && AsTensorTypeLike(result_type) && source && source->memref_);
      if (share) {
        auto new_type = CloneTypeWithMemRef(result_type, source->memref_, source->GetMemorySpace());
        auto new_rv =
            std::make_shared<Var>(new_return_vars[i]->name_hint_, new_type, new_return_vars[i]->span_);
        borrowed_.BindAlias(new_rv, yield_var);
        var_map_[old_return_vars[i]] = new_rv;
        patched.push_back(new_rv);
        changed = true;
      } else {
        patched.push_back(new_return_vars[i]);
      }
    }
    return {std::move(patched), changed};
  }

  std::map<VarPtr, VarPtr> var_map_;
  ReservedMatStorage reserved_;
  BorrowedTileRoots borrowed_;
  std::set<MemRefPtr> non_dense_view_memrefs_;
  const DeclaredAllocMap& declared_allocs_;
  const backend::Backend* backend_ = nullptr;
  const backend::AscendCrossCoreSpec* cross_core_spec_ = nullptr;
  FunctionType func_type_ = FunctionType::InCore;
  ProgramPtr program_;
  const VectorCastAlignment& align_vectors_;
  TupleResultStorage tuple_results_;
  uint64_t next_id_ = 0;
};

struct PreparedFunction {
  GlobalVarPtr gv;
  FunctionPtr func;
  MemoryPlanner planner = MemoryPlanner::PyPTO;
  std::unique_ptr<VectorCastAlignment> align_vectors;
  DeclaredAllocMap declared_allocs;
  std::map<std::string, std::vector<const Var*>> allocs_by_name;
};

struct GroupMembers {
  std::string aic_name;
  std::string aiv_name;
};

struct ResolvedGroupContext {
  std::string group_name;
  std::string aic_name;
  std::string aiv_name;
};

ResolvedGroupContext ValidateCrossCoreGroup(
    const PreparedFunction& pf, const DeclaredAlloc& alloc, const backend::AscendCrossCoreSpec* cross_core,
    const std::map<std::string, GroupMembers>& group_members_map,
    const std::map<std::string, std::set<std::string>>& func_to_groups,
    const std::map<std::string, PreparedFunction>& prepared) {
  CHECK_SPAN(pf.func->func_type_ == FunctionType::AIC || pf.func->func_type_ == FunctionType::AIV,
             alloc.FirstSpan())
      << "Cross-core MemRef '" << alloc.base_name << "' (scope=MemRefScope.Group) is only valid in "
      << "AIC/AIV kernels, got " << FunctionTypeToString(pf.func->func_type_) << " function '"
      << pf.func->name_ << "'";
  CHECK_SPAN(alloc.space.has_value() && IsCrossCoreShareableSpace(*alloc.space), alloc.FirstSpan())
      << "Cross-core MemRef '" << alloc.base_name << "' (scope=MemRefScope.Group) only supports "
      << "Mat (L1) and Vec (UB) memory spaces, got "
      << (alloc.space.has_value() ? MemorySpaceToString(*alloc.space) : std::string("unset"));
  CHECK_SPAN(!cross_core || !cross_core->requires_gm_pipe_buffer, alloc.FirstSpan())
      << "Cross-core MemRef '" << alloc.base_name
      << "' requires direct on-chip cross-core visibility (Ascend950/A5). This target requires GM pipe "
         "buffering; use a GM TPipe or GM pl.Tensor with FFTS instead.";
  CHECK_SPAN(pf.planner != MemoryPlanner::PtoAS, alloc.FirstSpan())
      << "Cross-core MemRef '" << alloc.base_name
      << "' is not supported under memory_planner=PTOAS because PTOAS owns local memory planning; "
         "compile with memory_planner=PYPTO or DSA_RP.";

  const auto groups_it = func_to_groups.find(pf.func->name_);
  CHECK_SPAN(groups_it != func_to_groups.end() && !groups_it->second.empty(), alloc.FirstSpan())
      << "Cross-core MemRef '" << alloc.base_name << "' in kernel '" << pf.func->name_
      << "' is not part of any pl.group (FunctionType.Group).";
  CHECK_SPAN(groups_it->second.size() == 1, alloc.FirstSpan())
      << "Cross-core MemRef '" << alloc.base_name << "' in kernel '" << pf.func->name_
      << "' belongs to multiple pl.group functions; a kernel using cross-core MemRef may only belong "
         "to one Group.";

  const std::string& group_name = *groups_it->second.begin();
  const GroupMembers& members = group_members_map.at(group_name);
  CHECK_SPAN(!members.aic_name.empty() && !members.aiv_name.empty() && prepared.count(members.aic_name) &&
                 prepared.count(members.aiv_name),
             alloc.FirstSpan())
      << "Cross-core MemRef '" << alloc.base_name << "' in Group '" << group_name
      << "' requires both AIC and AIV member kernels in the program.";

  const std::string& peer_name =
      (pf.func->func_type_ == FunctionType::AIC) ? members.aiv_name : members.aic_name;
  // The named declaration can be on either side. Check both endpoints
  // before promoting a local declaration on the physical owner.
  CHECK_SPAN(func_to_groups.at(peer_name).size() == 1, alloc.FirstSpan())
      << "Cross-core MemRef '" << alloc.base_name << "' in kernel '" << peer_name
      << "' belongs to multiple pl.group functions; a kernel using cross-core MemRef may only belong "
         "to one Group.";
  CHECK_SPAN(prepared.at(peer_name).planner != MemoryPlanner::PtoAS, alloc.FirstSpan())
      << "Cross-core MemRef '" << alloc.base_name << "' in Group '" << group_name
      << "' cannot link with peer kernel '" << peer_name
      << "' compiled with memory_planner=PTOAS; compile both kernels with memory_planner=PYPTO or DSA_RP.";

  return {group_name, members.aic_name, members.aiv_name};
}

/// Phase A: normalize, materialize level3 scratch, and collect declared allocs.
PreparedFunction PrepareFunction(const GlobalVarPtr& gv, const FunctionPtr& func,
                                 const backend::Backend* target, bool requires_level3_tmp_scratch) {
  // Lowering may introduce constant SSA aliases after the early Simplify pass.
  // Normalize them with the shared transformation before building addresses,
  // including when InitMemRef is invoked outside the default pipeline.
  auto normalized_func =
      NormalizeStmtStructure(transform_utils::SimplifyFunction(func, /*constants_only=*/true));

  // PTOAS level2 owns implicit-tmp materialization as part of PlanMemory. PyPTO
  // and DSA-RP instead emit fixed addresses and invoke level3. CI/TCVT scratch
  // requirements come from the backend, while TSORT32 scratch is level-driven.
  const auto planner = GetFunctionMemoryPlanner(func);
  if (target != nullptr && (planner == MemoryPlanner::PyPTO || planner == MemoryPlanner::DsaRP)) {
    MaterializePtoScratchMutator materializer(target, requires_level3_tmp_scratch);
    normalized_func = materializer.VisitFunction(normalized_func);
  } else if (target != nullptr && planner == MemoryPlanner::PtoAS) {
    MaterializePtoScratchMutator materializer(target, requires_level3_tmp_scratch, normalized_func->body_);
    normalized_func = materializer.VisitFunction(normalized_func);
  }

  // Collect author-declared allocations (`pl.Tile[..., pl.MemRef("name"), ...]`)
  // up front: a declared allocation's size is the max over ALL tiles bound to it
  // across the function (and, for Group pairs, across both sibling kernels).
  auto align_vectors =
      std::make_unique<VectorCastAlignment>(normalized_func->GetAttr<bool>(kTensorRowQuantVectorsAttr));
  if (align_vectors->enabled) align_vectors->VisitStmt(normalized_func->body_);
  DeclaredAllocCollector declared_alloc_collector(target, *align_vectors, normalized_func->body_);
  declared_alloc_collector.VisitStmt(normalized_func->body_);
  DeclaredAllocMap declared_allocs = std::move(declared_alloc_collector.buffers);

  // The isolation guarantee is enforced by MemoryReuse under PYPTO and by the
  // allocation constraints under DSA-RP. PTOAS replaces PyPTO memory planning
  // wholesale; honoring the declaration's allocation but not its isolation
  // would hand back exactly the coalescing the author declared it to prevent,
  // so reject the unsupported combination rather than degrade quietly.
  //
  // A MULTI-SLOT local declaration is the exception: it lowers to a ptoas
  // `pto.alloc_multi_tile` region whose slots ptoas keeps disjoint. Cross-core
  // `kGroup` declarations are rejected separately with a dedicated message in
  // Phase B so they never masquerade as a single-slot error.
  if (planner == MemoryPlanner::PtoAS) {
    for (const auto& [base, alloc] : declared_allocs) {
      if (alloc.scope == MemRefScope::kGroup) continue;
      CHECK(alloc.slot_count > 1)
          << "A single-slot declared allocation (pl.MemRef(\"" << base->name_hint_
          << "\")) is not supported under memory_planner=PTOAS: ptoas owns memory planning and "
             "would be free to coalesce the allocations you separated. Declare it with "
             "pl.MemRef(slots=N) — N slots become one ptoas multi-buffer region whose slots ptoas "
             "keeps disjoint — or compile with the default PyPTO memory planner.";
    }
  }

  std::map<std::string, std::vector<const Var*>> allocs_by_name;
  for (const auto& [base, alloc] : declared_allocs) {
    if (!alloc.base_name.empty()) allocs_by_name[alloc.base_name].push_back(base);
  }

  return PreparedFunction{gv,
                          std::move(normalized_func),
                          planner,
                          std::move(align_vectors),
                          std::move(declared_allocs),
                          std::move(allocs_by_name)};
}

// A slot index must advance by the same number of bytes on both cores,
// even when they bind tiles with different shapes or element widths.
void BindSharedAllocation(DeclaredAlloc& owner, DeclaredAlloc& peer, const std::string& shared_id,
                          MemorySpace space, const MemoryAllocatorPolicy& policy) {
  const uint64_t alignment =
      std::max({owner.slot_alignment, peer.slot_alignment, CrossCoreSlotAlignment(policy, space)});
  const uint64_t capacity = owner.slot_bytes ? owner.slot_bytes : peer.slot_bytes;
  const uint64_t required = std::max(owner.max_raw_slot_bytes, peer.max_raw_slot_bytes);
  CHECK_SPAN(!capacity || required <= capacity,
             owner.max_raw_slot_bytes >= peer.max_raw_slot_bytes ? owner.FirstSpan() : peer.FirstSpan())
      << "Cross-core MemRef '" << shared_id << "' requires " << required
      << " bytes per slot, exceeding slot_bytes (" << capacity << " bytes).";
  const uint64_t stride = AlignUp(capacity ? capacity : required, alignment, peer.FirstSpan());
  for (auto* decl : {&owner, &peer}) {
    if (const auto& view = decl->misaligned_view) {
      CHECK_SPAN(false, view->span_) << "Tile '" << view->name_hint_ << "' in cross-core MemRef '"
                                     << shared_id << "' requires a byte offset aligned to " << alignment
                                     << " bytes.";
    }
    decl->scope = MemRefScope::kGroup;
    decl->shared_id = shared_id;
    decl->slot_alignment = alignment;
    decl->slot_size = stride;
    decl->slot_bytes = capacity;
  }
  peer.is_remote = true;
}

/// Phase B: link cross-core Group declarations and unify slot geometry across
/// each matched owner/peer pair before any MemRef is materialized.
void ResolveCrossCorePairs(const ProgramPtr& program, const backend::AscendCrossCoreSpec* cross_core,
                           const MemoryAllocatorPolicy& policy,
                           std::map<std::string, PreparedFunction>& prepared) {
  std::map<std::string, GroupMembers> group_members_map;
  std::map<std::string, std::set<std::string>> func_to_groups;
  for (const auto& [_, func] : program->functions_) {
    if (!func || func->func_type_ != FunctionType::Group) continue;
    const auto info = FindGroupCallees(func, program);
    group_members_map[func->name_] = GroupMembers{info.aic_name, info.aiv_name};
    if (!info.aic_name.empty()) func_to_groups[info.aic_name].insert(func->name_);
    if (!info.aiv_name.empty()) func_to_groups[info.aiv_name].insert(func->name_);
  }

  std::vector<std::pair<std::string, const Var*>> explicit_group_owners;
  std::set<std::string> seen_shared_ids;

  for (auto& [func_name, pf] : prepared) {
    const FunctionType func_type = pf.func->func_type_;
    const bool in_group = func_to_groups.count(func_name) != 0;
    for (auto& [base, alloc] : pf.declared_allocs) {
      const bool explicit_group = (alloc.scope == MemRefScope::kGroup);
      // A named declaration on the other core requests shared storage
      // only inside a Group. Local names on their own remain independent.
      const auto space = alloc.space.value_or(MemorySpace::DDR);
      const bool remote = IsUnownedOnChipSpace(func_type, space);
      if (!explicit_group && !(in_group && remote)) continue;

      const auto group =
          ValidateCrossCoreGroup(pf, alloc, cross_core, group_members_map, func_to_groups, prepared);
      CHECK_SPAN(!alloc.base_name.empty(), alloc.FirstSpan())
          << "Cross-core MemRef in kernel '" << func_name
          << "' must have a non-empty name to match across Group kernels.";
      if (!remote) {
        explicit_group_owners.emplace_back(func_name, base);
        continue;
      }

      const std::string& owner_name = (func_type == FunctionType::AIC) ? group.aiv_name : group.aic_name;
      auto& owner_pf = prepared.at(owner_name);
      const auto owner_it = owner_pf.allocs_by_name.find(alloc.base_name);
      CHECK_SPAN(owner_it != owner_pf.allocs_by_name.end() && !owner_it->second.empty(), alloc.FirstSpan())
          << "Cross-core MemRef '" << alloc.base_name << "' in peer kernel '" << func_name << "' (Group '"
          << group.group_name << "') has no matching declaration in owner kernel '" << owner_name << "'.";
      CHECK_SPAN(owner_it->second.size() == 1, alloc.FirstSpan())
          << "Cross-core MemRef '" << alloc.base_name << "' in peer kernel '" << func_name << "' (Group '"
          << group.group_name << "') matches multiple declarations in owner kernel '" << owner_name << "'.";

      const Var* owner_base = owner_it->second.front();
      auto& owner_alloc = owner_pf.declared_allocs.at(owner_base);
      if (explicit_group) {
        CHECK_SPAN(owner_alloc.scope == MemRefScope::kGroup, alloc.FirstSpan())
            << "Cross-core MemRef '" << alloc.base_name << "' (scope=MemRefScope.Group) in peer kernel '"
            << func_name << "' (Group '" << group.group_name << "') cannot link with Local declaration in "
            << "owner kernel '" << owner_name << "'. Declare both with scope=ir.MemRefScope.Group.";
      }
      CHECK_SPAN(owner_alloc.space == space, alloc.FirstSpan())
          << "Cross-core MemRef '" << alloc.base_name << "' in Group '" << group.group_name
          << "' has mismatched memory spaces: owner '" << owner_name << "' uses "
          << (owner_alloc.space.has_value() ? MemorySpaceToString(*owner_alloc.space) : std::string("unset"))
          << " while peer '" << func_name << "' uses " << MemorySpaceToString(space) << ".";
      CHECK_SPAN(owner_alloc.slot_count == alloc.slot_count, alloc.FirstSpan())
          << "Cross-core MemRef '" << alloc.base_name << "' in Group '" << group.group_name
          << "' has mismatched slot counts: owner '" << owner_name << "' has " << owner_alloc.slot_count
          << " while peer '" << func_name << "' has " << alloc.slot_count << ".";
      CHECK_SPAN(
          owner_alloc.slot_bytes == 0 || alloc.slot_bytes == 0 || owner_alloc.slot_bytes == alloc.slot_bytes,
          alloc.FirstSpan())
          << "Cross-core MemRef '" << alloc.base_name << "' in Group '" << group.group_name
          << "' has mismatched slot_bytes: owner '" << owner_name << "' has " << owner_alloc.slot_bytes
          << " while peer '" << func_name << "' has " << alloc.slot_bytes << ".";

      const std::string shared_id = BuildSharedMemRefId(group.group_name, alloc.base_name);
      CHECK_SPAN(seen_shared_ids.insert(shared_id).second, alloc.FirstSpan())
          << "Cross-core MemRef '" << alloc.base_name << "' in Group '" << group.group_name
          << "' is declared more than once in peer kernel '" << func_name << "'.";

      BindSharedAllocation(owner_alloc, alloc, shared_id, space, policy);
    }
  }

  for (const auto& [owner_func_name, owner_base] : explicit_group_owners) {
    const auto& owner_alloc = prepared.at(owner_func_name).declared_allocs.at(owner_base);
    CHECK_SPAN(owner_alloc.shared_id.has_value(), owner_alloc.FirstSpan())
        << "Cross-core MemRef '" << owner_alloc.base_name << "' (scope=MemRefScope.Group) in owner kernel '"
        << owner_func_name << "' has no matching declaration in its peer Group kernel.";
  }
}

/// Phase C: rewrite one prepared function so every Var carries a MemRef.
void MaterializeFunctionMemRefs(PreparedFunction& pf, const backend::Backend* target,
                                const ProgramPtr& program) {
  InitMemRefMutator mutator(pf.declared_allocs, target, pf.func->func_type_, program, *pf.align_vectors);

  std::vector<VarPtr> new_params;
  new_params.reserve(pf.func->params_.size());
  for (const auto& var : pf.func->params_) {
    auto new_param = mutator.GetNewVar(var);
    INTERNAL_CHECK_SPAN(new_param, var->span_) << "Failed to get new param";
    new_params.push_back(new_param);
  }

  auto new_body = mutator.VisitStmt(pf.func->body_);

  auto result_func = MutableCopy(pf.func);
  result_func->params_ = std::move(new_params);
  result_func->body_ = std::move(new_body);
  // This rebuild bypasses IRMutator::VisitFunction. Return shapes such as
  // tensor.dim(x, 0) and parameter-valued attrs must refer to the fresh Vars.
  for (auto& type : result_func->return_types_) {
    type = mutator.RemapReturnType(type);
  }
  for (auto& [key, value] : result_func->attrs_) {
    if (auto remapped =
            MapAttrExprs(value, [&mutator](const ExprPtr& expr) { return mutator.VisitExpr(expr); })) {
      value = std::move(*remapped);
    }
  }
  pf.func = std::move(result_func);
}

/// Emit one allocation for each root, including proxies used for remote writes.
void FinalizeFunctionAllocs(PreparedFunction& pf) {
  // Collect ALL MemRefs (DDR gets tensor.alloc, on-chip gets tile.alloc)
  memref_collectors::MemRefWithSpaceCollector collector(/*skip_ddr=*/false);
  std::set<const Var*> param_bases;
  for (const auto& param : pf.func->params_) {
    if (auto mr = GetTypeMemRef(param->GetType()); mr && *mr && (*mr)->base_) {
      param_bases.insert((*mr)->base_.get());
    }
    collector.VisitExpr(param);
  }
  collector.VisitStmt(pf.func->body_);

  const auto& memrefs = collector.memrefs;
  if (memrefs.empty()) return;

  // Deduplicate by base_ Ptr — one alloc per unique base
  auto seen_bases = cross_core_pipe::CollectReservedMatBases(pf.func->body_);
  std::vector<StmtPtr> alloc_stmts;
  alloc_stmts.reserve(memrefs.size());
  for (const auto& [memref, memory_space] : memrefs) {
    if (seen_bases.insert(memref->base_.get()).second) {
      // A declared allocation covers all its slots; the MemRef that happens to be
      // seen first names only one of them, so take the size and cross-core
      // identity from the unified declaration table.
      auto declared = pf.declared_allocs.find(memref->base_.get());
      const bool pinned = declared != pf.declared_allocs.end();
      const auto owner = ForeignPrivateOwner(pf.func->func_type_, memory_space);
      if (owner && param_bases.count(memref->base_.get()) == 0) {
        const Span err_span = pinned ? declared->second.FirstSpan() : pf.func->span_;
        CHECK_SPAN(false, err_span) << "Kernel '" << pf.func->name_ << "' ("
                                    << FunctionTypeToString(pf.func->func_type_)
                                    << ") cannot allocate on-chip memory space "
                                    << MemorySpaceToString(memory_space) << "; "
                                    << MemorySpaceToString(memory_space) << " is private to "
                                    << FunctionTypeToString(*owner) << " kernels.";
      }
      auto alloc_size = pinned ? std::make_optional(declared->second.TotalSize()) : std::optional<uint64_t>{};
      const std::optional<std::string> shared_id = pinned ? declared->second.shared_id : std::nullopt;
      const bool is_remote = pinned && declared->second.is_remote;
      alloc_stmts.push_back(
          CreateAllocStatement(memref, memory_space, pinned, alloc_size, shared_id, is_remote));
    }
  }

  auto result_func = MutableCopy(pf.func);
  result_func->body_ = InsertAllocsIntoBody(pf.func->body_, alloc_stmts);
  pf.func = std::move(result_func);
}

}  // namespace

// Factory function
namespace pass {
/**
 * @brief Initialize MemRef for all variables across a Program.
 *
 * Runs in three program-level phases so cross-core `pl.MemRef` declarations in
 * a `pl.group` can unify their slot geometry and remote-write visibility:
 * - Phase A: normalize, materialize level3 scratch, and collect declarations.
 * - Phase B: resolve Group topology, link owner/peer pairs, and unify geometry.
 * - Phase C: materialize MemRefs and allocation statements, then check
 *   register reads against the complete program.
 */
Pass InitMemRef() {
  return CreateProgramPass(
      [](const ProgramPtr& program) {
        return_lineage::ScopedTraceCache lineage_cache;
        const auto* ctx = PassContext::Current();
        const backend::Backend* target = nullptr;
        if (backend::BackendConfig::IsConfigured()) {
          target = ctx ? ctx->GetBackend() : backend::GetBackend();
        }
        const auto* spec = target ? target->GetExtension<backend::AscendTargetSpec>() : nullptr;
        const auto* cross_core = target ? target->GetExtension<backend::AscendCrossCoreSpec>() : nullptr;
        const bool requires_level3_tmp_scratch = spec && spec->toolchain.requires_level3_tmp_scratch;
        MemoryAllocatorPolicyPtr policy =
            target ? target->CreateMemoryAllocatorPolicy() : std::make_unique<DefaultMemoryAllocatorPolicy>();
        INTERNAL_CHECK(policy) << "Backend::CreateMemoryAllocatorPolicy() returned null";

        // Phase A: per-function normalization, scratch materialization, and declaration collection.
        std::map<std::string, PreparedFunction> prepared;
        for (const auto& [gv, function] : program->functions_) {
          // Helper storage is borrowed from each launch caller; allocating here would
          // give the helper an unrelated UB/GM buffer instead of its supplied operand.
          if (!function || function->func_type_ == FunctionType::SIMT ||
              function->func_type_ == FunctionType::VF) {
            continue;
          }
          const bool inserted = prepared
                                    .emplace(function->name_, PrepareFunction(gv, function, target,
                                                                              requires_level3_tmp_scratch))
                                    .second;
          INTERNAL_CHECK(inserted) << "Internal error: duplicate function name '" << function->name_
                                   << "' in Program during InitMemRef";
        }

        // Phase B: Group topology and cross-core resolution / joint geometry unification.
        ResolveCrossCorePairs(program, cross_core, *policy, prepared);

        auto result = MutableCopy(program);
        for (auto& [_, pf] : prepared) {
          MaterializeFunctionMemRefs(pf, target, program);
          FinalizeFunctionAllocs(pf);
          result->functions_[pf.gv] = pf.func;
        }
        VerifyProgramRegMemoryInitialization(result);
        return ProgramPtr(result);
      },
      "InitMemRef", kInitMemRefProperties);
}
}  // namespace pass

// ============================================================================
// HasMemRefs property verifier
// ============================================================================

namespace {

/**
 * @brief Checks all TileType variables have MemRef initialized.
 */
class HasMemRefsVerifier : public IRVisitor {
 public:
  HasMemRefsVerifier(std::vector<Diagnostic>& diagnostics, ProgramPtr program)
      : diagnostics_(diagnostics), program_(std::move(program)) {}

  void VisitExpr_(const IterArgPtr& op) override {
    IRVisitor::VisitExpr_(op);
    TrackBufferLessAlias(op, op->initValue_);
    tuple_results_.Copy(op, op->initValue_);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    IRVisitor::VisitLoopStmt_(op);
    TrackLoopResults(op->return_vars_, op->iter_args_);
    tuple_results_.JoinLoop(op->return_vars_, op->iter_args_, op->body_);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    IRVisitor::VisitStmt_(op);
    auto then_yield = op->then_body_;
    auto else_yield = op->else_body_;
    tuple_results_.JoinBranches(op);
    for (size_t i = 0; i < op->return_vars_.size() && i < then_yield->yield_values_.size() &&
                       i < else_yield->yield_values_.size();
         ++i) {
      if (borrowed_.Find(then_yield->yield_values_[i]) == borrowed_.Find(else_yield->yield_values_[i])) {
        TrackBufferLessAlias(op->return_vars_[i], then_yield->yield_values_[i]);
      }
    }
  }

  void VisitStmt_(const SimtLaunchStmtPtr& op) override {
    for (const auto& result : op->results_) {
      if (As<TileType>(result->GetType()) && !GetTypeMemRef(result->GetType())) {
        diagnostics_.emplace_back(DiagnosticSeverity::Error, "HasMemRefs", 0,
                                  "SIMT Tile result has no initialized output storage", result->span_);
      }
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const AssignStmtPtr& op) override {
    if (!op || !op->var_ || !op->var_->GetType()) return;
    if (auto call = As<Call>(op->value_)) {
      if (auto helper = ResolveVFCall(call, program_)) {
        auto aliases = VFReturnedArguments(helper, call);
        if (aliases.size() == 1) {
          TrackBufferLessAlias(op->var_, aliases[0]);
        } else {
          tuple_results_.Record(op->var_, aliases, borrowed_);
        }
      }
    }
    borrowed_.TrackAddress(op->var_, op->value_);
    tuple_results_.Copy(op->var_, op->value_);
    if (auto storage = tuple_results_.Project(op->value_)) borrowed_.Bind(op->var_, storage->root);
    auto tile_type = std::dynamic_pointer_cast<const TileType>(op->var_->GetType());
    if (tile_type && !tile_type->memref_.has_value()) {
      borrowed_.Bind(op->var_, borrowed_.Definition(op->var_, op->value_));
      if (!borrowed_.Find(op->var_)) {
        diagnostics_.emplace_back(
            DiagnosticSeverity::Error, "HasMemRefs", 0,
            "TileType variable '" + op->var_->name_hint_ + "' has no MemRef initialized", op->var_->span_);
      }
    }
    IRVisitor::VisitStmt_(op);
  }

 private:
  void TrackBufferLessAlias(const VarPtr& var, const ExprPtr& source) {
    auto tile = As<TileType>(var->GetType());
    if (tile && !tile->memref_) borrowed_.BindAlias(var, source);
  }

  void TrackLoopResults(const std::vector<VarPtr>& results, const std::vector<IterArgPtr>& iter_args) {
    for (size_t i = 0; i < results.size() && i < iter_args.size(); ++i) {
      TrackBufferLessAlias(results[i], iter_args[i]);
    }
  }

  BorrowedTileRoots borrowed_;
  std::vector<Diagnostic>& diagnostics_;
  ProgramPtr program_;
  TupleResultStorage tuple_results_;
};

}  // namespace

class HasMemRefsPropertyVerifierImpl : public PropertyVerifier {
 public:
  [[nodiscard]] std::string GetName() const override { return "HasMemRefs"; }

  void Verify(const ProgramPtr& program, std::vector<Diagnostic>& diagnostics) override {
    if (!program) return;
    return_lineage::ScopedTraceCache lineage_cache;
    for (const auto& [gv, func] : program->functions_) {
      if (!func || !func->body_ || func->func_type_ == FunctionType::VF) continue;
      HasMemRefsVerifier verifier(diagnostics, program);
      verifier.VisitStmt(func->body_);
    }
  }
};

PropertyVerifierPtr CreateHasMemRefsPropertyVerifier() {
  return std::make_shared<HasMemRefsPropertyVerifierImpl>();
}

}  // namespace ir
}  // namespace pypto
