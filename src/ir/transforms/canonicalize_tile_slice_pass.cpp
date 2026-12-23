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

/// CanonicalizeTileSlice
/// ---------------------
/// Lowers a ``tile.slice`` into the canonical ``tile.extract`` form so that
/// movement is unified on ``pto.textract`` — Mat-resident slices (folded into
/// matmul / ``tile.extract`` consumers), Vec slices that need materialization
/// for ``tile.col_expand_*`` (#1640, #2010), and Vec slices whose byte address
/// is not provably 32-byte aligned (#1789).
///
/// A ``tile.slice`` whose result tile is ``Mem.Mat`` is a legal high-level
/// "sub-window of a Mat tile" construct — ``FlattenTileNdTo2D`` emits one per
/// batch page when it unrolls a ``tile.batch_matmul`` (the page offset is
/// ``batch_index * page_rows``; for a leading-dim-1 batch the offset is 0 and
/// the window covers the whole tile, but it is still a ``tile.slice``).
/// PTO ISA supports ``pto.subview`` on Mat as a zero-copy alias (no data
/// movement), but a standalone Mat slice followed by a consumer that triggers
/// lazy materialization would attempt a ``loc=mat -> loc=mat``
/// ``pto.textract`` — an unsupported L1→L1 DMA path.
///
/// This pass eliminates Mat-resident ``tile.slice`` nodes whose consumers it
/// can canonicalize by folding the offset into each consumer:
///
///   * Consumed by ``tile.extract(s, ir, ic, shape)`` — the extract reads the
///     slice's source directly and the slice offset is added into ``ir`` /
///     ``ic``:
///         extract(slice(src, _, [or, oc]), ir, ic, shape)
///       == extract(src, ir + or, ic + oc, shape)
///
///   * Consumed by a ``tile.matmul`` / ``tile.matmul_acc`` / ``tile.matmul_bias``
///     operand — the operand is replaced by a fresh
///     ``tile.extract(src, or, oc, shape, target_memory=Left|Right)`` (Left for
///     the lhs operand, Right for the rhs).  This is the same Mat->Left/Right
///     extract that ``AutoTileMatmulL0`` emits for tiled matmuls.
///
/// It also canonicalizes a **Vec** ``tile.slice`` consumed by the
/// ``tile.col_expand_*`` family (issues #1640, #2010).  Those ops cannot read a
/// ``pto.subview`` operand, so codegen lazily materializes the slice via
/// ``pto.textract`` into the slice's own result buffer — and because
/// ``tile.slice`` inherits its source's memory, that buffer sits *inside the
/// still-live source*.  The extract is therefore performed in place over its own
/// input, which is safe only when it is an identity copy.  Two things must hold:
///
///   * the destination **address** must be right — a const offset is folded into
///     ``base + off``, but a dynamic one cannot be encoded as a ``ConstInt``
///     address and falls back to the bare source base, so the extracted window
///     lands on the source's row 0 (#1640);
///   * the destination **layout** must match — the slice buffer is dense (row
///     pitch = slice cols) while the source window is strided (row pitch = base
///     cols).  These coincide only for a *contiguous* window: a single row, or a
///     window spanning every column.  A column slice of a multi-row tile
///     (``t[:, a:b]``) repacks strided -> dense on top of its own source and
///     destroys it — only row 0 survives, since its dense destination happens to
///     equal its source address (#2010).
///
/// Whenever either condition fails, the operand is replaced by a fresh
/// ``tile.extract(src, or, oc, shape, target_memory=Vec)`` — whose result gets
/// its own non-inherited allocation — which removes the aliasing.  An aligned
/// identity-copy 3-argument slice is left untouched so it keeps sharing the
/// source buffer.  Full-rank, non-transposed 4-argument Vec slices carrying an
/// explicit ``valid_shape`` (and 3-argument Vec slices or plain SSA aliases
/// chained on them) are always materialized for ``tile.col_expand_*`` — and
/// materialized when unaligned for ordinary read operands — with
/// ``tile.set_validshape`` appended whenever the valid extent is narrowed.
///
/// Finally, PTO vector instructions require their tile operands' base addresses
/// to be 32-byte aligned.  A zero-copy Vec subview inherits
/// ``base + (row * base_cols + col) * storage_bits``; a column slice such as
/// ``fp32_tile[:, 1:2]`` therefore starts four bytes past an aligned allocation.
/// For every ordinary consumer of such a slice, this pass inserts a fresh Vec
/// ``tile.extract``.  The extract result has its own aligned allocation, while
/// slices whose offset is provably aligned remain zero-copy. Dynamic offsets
/// are handled conservatively, but scalar SSA arithmetic can prove alignment:
/// a dynamic row is safe when its known multiple times the base row stride is
/// aligned, and a dynamic column is safe when its known multiple times the
/// element storage width is aligned.
///
/// **Where a Vec extract goes.**  Both Vec materializations above replace the
/// slice's *definition* with the ``tile.extract`` whenever that is provably
/// equivalent, so the copy stays where the author wrote the slice — in
/// particular inside the same ``pl.split_aiv`` region, rather than being moved
/// into a consumer's region — and a slice with several consumers is copied
/// once.  A slice is a view, so an extract at the definition reads the source
/// earlier than the consumer would; the two agree only when nothing writes that
/// storage in between.  When any write in the function may reach it (an in-place
/// or accumulate op, hardware scratch, or an opaque call on a Var sharing its
/// storage), the extract is instead placed immediately before each consumer.
/// A chained slice of a definition-site extract is rebased onto the extract.
///
/// Last, the pass **rejects** the col-major (``Acc`` / L0C) dual of the #2010
/// contiguity condition when the slice is a matmul *accumulator*.  Here there is
/// no repair to apply — an ``Acc`` window cannot be copied out and back, because
/// nothing in the memory graph points into ``Acc`` — so the only correct
/// response is a diagnostic.  In L0C's NZ layout block ``(r_b, c_b)`` of an
/// ``[M, N]`` tile sits at ``(c_b * M/16 + r_b) * fractal``, so a window is
/// contiguous only when it spans the parent's full row extent or occupies a
/// single 16-column block.  A row slice of a multi-block-column accumulator is
/// therefore strided, and the MAD cannot express a destination stride: pto-isa's
/// ``TMATMUL_ACC_IMPL`` forwards the destination as a bare ``.data()`` pointer
/// and derives ``m`` from the *left operand*, so ``TileRes::Rows`` — the only
/// carrier of the parent stride — is discarded at the intrinsic boundary.  ptoas
/// preserves it faithfully up to that point (``getSubviewPhysicalType`` keeps the
/// parent shape and narrows via ``valid``); the information is lost in the last
/// call.  Without this guard the kernel silently computes wrong results, with
/// only the first 16 columns of each row tile correct.
///
/// Tracked upstream as hw-native-sys/pto-isa#253.  **This guard is scoped to
/// that defect, not to a property of the DSL** — a row window of an ``Acc`` tile
/// is a legitimate thing to write, and the IR expresses it correctly all the way
/// down.  If pto-isa gains a destination stride (or otherwise passes
/// ``TileRes::Rows`` into ``mad``), the shape becomes representable and this
/// rejection must be relaxed or deleted, not kept as a permanent DSL rule.
///
/// The window an accumulator operand names is rarely the ``tile.slice`` result
/// Var itself.  Hoisting the slice out of the K loop — the natural spelling,
/// since the window does not change per K step — turns the in-body operand into
/// a loop ``IterArg``; a shape-preserving ``tile.reshape`` of the window is
/// another SSA name for the same bytes.  ``SliceCollector`` therefore records a
/// window not only for the slice result but for every Var reached from it along
/// an *identity-preserving* edge (see ``SliceCollector::BindWindowAlias``), so
/// the guard's lookup answers "which window does this operand name", not "is
/// this operand a slice".  Widening that reach must never widen what the guard
/// *rejects*: an edge is recorded only when both ends provably describe the same
/// window extent, and anything unproven is left unrecorded — which reproduces
/// the pre-existing silence rather than guessing.
///
/// A loop's *back* edge is the one place a single Var names two different
/// windows — the initializer's on iteration 0, the yielded one afterwards — so
/// it is checked rather than recorded, and only when the loop provably runs more
/// than once (``SliceCollector::ResolveLoopEdges``).
///
/// **This guard can reject a shape the compiler itself emitted**, so the
/// diagnostic below must explain a window the user may never have written.
/// ``FlattenTileNdTo2D`` used to be the source of exactly that: it stacked the
/// pages of a batched accumulator along rows, so a ``tile.batch_matmul_acc``
/// wider than 16 columns produced the rejected window with no ``tile.slice`` in
/// the kernel source.  It now packs those pages along *columns* — the accepted
/// full-row-extent shape — and reports the batch shapes it cannot pack with its
/// own diagnostic, so that lowering no longer reaches here.  The rejection stays
/// as the backstop for any future pass that re-introduces a strided accumulator
/// destination.
///
/// After all consumers are rewritten the now-dead ``tile.slice`` is dropped
/// (a slice materialized at its definition has no ``tile.slice`` left to drop).
/// Chained slices (a slice of a slice) are peeled, accumulating the offset.
///
/// Pipeline position: right after ``AutoTileMatmulL0`` (so the per-iter
/// ``tile.extract``s that read the batch-page slices already exist) and before
/// ``InferTileMemorySpace``.

#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/ascend_target_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/backend/common/backend_config.h"
#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/storage_size.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/base/mutator.h"
#include "pypto/ir/transforms/base/visitor.h"
#include "pypto/ir/transforms/op_conversion_registry.h"
#include "pypto/ir/transforms/pass_context.h"
#include "pypto/ir/transforms/pass_properties.h"
#include "pypto/ir/transforms/passes.h"
#include "pypto/ir/transforms/utils/mutable_copy.h"
#include "pypto/ir/transforms/utils/op_predicates.h"
#include "pypto/ir/transforms/utils/tile_conversion_utils.h"
#include "pypto/ir/transforms/utils/transform_utils.h"
#include "pypto/ir/type.h"
#include "pypto/ir/type_inference.h"

namespace pypto {
namespace ir {
namespace pass {

using tile_view_semantics::TileLayoutSpec;

namespace {

constexpr const char* kPassName = "CanonicalizeTileSlice";

/// Build a canonical index add, folding ConstInt cases so a zero offset leaves
/// the original index untouched (avoids spurious ``ko + 0`` forms).
ExprPtr MakeCanonicalIndexAdd(const ExprPtr& lhs, const ExprPtr& rhs, const Span& span) {
  auto lhs_const = As<ConstInt>(lhs);
  auto rhs_const = As<ConstInt>(rhs);
  if (lhs_const && rhs_const) {
    return std::make_shared<ConstInt>(lhs_const->value_ + rhs_const->value_, DataType::INDEX, span);
  }
  if (lhs_const && lhs_const->value_ == 0) return rhs;
  if (rhs_const && rhs_const->value_ == 0) return lhs;
  return MakeAdd(lhs, rhs, span);
}

/// True if `type` is a TileType resident in `Mem.Mat`.
bool IsMatTile(const TypePtr& type) {
  auto tile = As<TileType>(type);
  if (!tile) return false;
  auto mem = tile->GetMemorySpace();
  return mem.has_value() && *mem == MemorySpace::Mat;
}

/// A canonical `tile.slice` peeled to its (non-slice) base tile plus the
/// accumulated row/column offset.  Covers both Mem.Mat slices (folded into
/// matmul / `tile.extract` consumers) and Vec slices (materialized for a
/// `tile.col_expand_mul` consumer, see #1640).
struct SliceInfo {
  VarPtr base;      ///< Tile the consumer's `tile.extract` should read from.
  ExprPtr off_row;  ///< Row offset to fold into the consumer index.
  ExprPtr off_col;  ///< Column offset to fold into the consumer index.
  std::optional<MemorySpace>
      memory_space;         ///< Result tile's space (nullopt until InferTileMemorySpace runs).
  bool is_mat;              ///< memory_space == Mem.Mat (drives the matmul/extract rewrite).
  VarPtr source;            ///< The slice's own operand, before peeling (== base unless chained).
  ExprPtr source_off_row;   ///< Row offset relative to `source`, before peeling.
  ExprPtr source_off_col;   ///< Column offset relative to `source`, before peeling.
  bool transposed = false;  ///< Vec coefficient coordinates swap the parent's axes.
};

/// Resolve a scalar Var that is known to be a direct ConstInt SSA definition.
ExprPtr ResolveKnownConstInt(const ExprPtr& expr,
                             const std::unordered_map<const Var*, ExprPtr>& known_consts) {
  auto var = AsVarLike(expr);
  if (!var) return expr;
  auto it = known_consts.find(var.get());
  return it == known_consts.end() ? expr : it->second;
}

/// Return a divisor of every possible value of `expr`, capped to the 256-bit
/// Vec alignment modulus. Unknown expressions are conservatively divisible by
/// one. Following scalar SSA definitions lets expressions such as
/// `block_idx * 32` prove an aligned column offset without pretending the
/// runtime value itself is constant.
int64_t KnownMultipleModuloAlignment(const ExprPtr& expr,
                                     const std::unordered_map<const Var*, ExprPtr>& scalar_defs,
                                     std::unordered_set<const Var*>& visiting) {
  constexpr int64_t modulus = 256;
  if (auto value = As<ConstInt>(expr)) {
    int64_t residue = value->value_ % modulus;
    if (residue < 0) residue += modulus;
    return std::gcd(residue, modulus);
  }
  if (auto var = AsVarLike(expr)) {
    auto it = scalar_defs.find(var.get());
    if (it == scalar_defs.end() || !visiting.insert(var.get()).second) return 1;
    int64_t multiple = KnownMultipleModuloAlignment(it->second, scalar_defs, visiting);
    visiting.erase(var.get());
    return multiple;
  }
  auto binary_multiple = [&](const BinaryExprPtr& binary, bool multiply) {
    int64_t lhs = KnownMultipleModuloAlignment(binary->left_, scalar_defs, visiting);
    int64_t rhs = KnownMultipleModuloAlignment(binary->right_, scalar_defs, visiting);
    return multiply ? std::gcd(lhs * rhs, modulus) : std::gcd(lhs, rhs);
  };
  if (auto add = As<Add>(expr)) return binary_multiple(add, false);
  if (auto sub = As<Sub>(expr)) return binary_multiple(sub, false);
  if (auto mul = As<Mul>(expr)) return binary_multiple(mul, true);
  return 1;
}

/// If `assign` is `var = tile.slice(src, shape, [off_row, off_col])`, return the
/// peeled base/offset.  `known` holds slices collected so far; a slice whose
/// source is itself a recorded slice is peeled through it (offsets summed), so
/// `base` is always a non-slice tile.
std::optional<SliceInfo> ParseSliceWindow(const AssignStmtPtr& assign,
                                          const std::unordered_map<const Var*, SliceInfo>& known,
                                          const std::unordered_map<const Var*, ExprPtr>& known_consts,
                                          bool require_canonical) {
  if (!assign || !assign->var_) return std::nullopt;
  auto call = As<Call>(assign->value_);
  if (!call || !call->op_ || !IsOp(call, "tile.slice")) return std::nullopt;
  // Rewrites require a plain window. An Acc slice may also spell out its full
  // valid extent. Writeback safety checks inspect the origins of all windows.
  if (call->args_.size() < 3) return std::nullopt;
  if (require_canonical && call->args_.size() != 3) {
    const auto tile = As<TileType>(assign->var_->GetType());
    const auto shape = As<MakeTuple>(call->args_[1]);
    const auto valid = call->args_.size() == 4 ? As<MakeTuple>(call->args_[3]) : nullptr;
    // An explicit full valid extent is also an exact Acc window.
    if (!tile || tile->memory_space_ != MemorySpace::Acc || !shape || !valid ||
        !tile_view_semantics::ShapeExprListsEquivalent(shape->elements_, valid->elements_)) {
      return std::nullopt;
    }
  }

  auto src = AsVarLike(call->args_[0]);
  if (!src) return std::nullopt;
  auto offset = As<MakeTuple>(call->args_[2]);
  if (!offset || offset->elements_.size() != 2) return std::nullopt;

  // Record the slice result's actual memory space.  This pass runs before
  // InferTileMemorySpace, so it may be unset (nullopt); that is treated as
  // "Vec-or-unassigned" by the col-expand rewrite (see TryRewriteColExpand).
  auto slice_tile = As<TileType>(assign->var_->GetType());
  std::optional<MemorySpace> memory_space = slice_tile ? slice_tile->GetMemorySpace() : std::nullopt;
  bool is_mat = IsMatTile(assign->var_->GetType());
  const ExprPtr source_off_row = ResolveKnownConstInt(offset->elements_[0], known_consts);
  const ExprPtr source_off_col = ResolveKnownConstInt(offset->elements_[1], known_consts);
  ExprPtr off_row = source_off_row;
  ExprPtr off_col = source_off_col;
  VarPtr base = src;
  bool transposed = false;
  // Peel a chained slice: src itself may be a slice we already recorded.
  auto it = known.find(src.get());
  if (it != known.end()) {
    base = it->second.base;
    transposed = it->second.transposed;
    off_row = MakeCanonicalIndexAdd(it->second.off_row, transposed ? source_off_col : source_off_row,
                                    assign->span_);
    off_col = MakeCanonicalIndexAdd(it->second.off_col, transposed ? source_off_row : source_off_col,
                                    assign->span_);
  }
  // An FP32 vector slice that drops the trailing unit axis is clamped back
  // to 2D by prepending a unit axis. Its logical row/column mapping therefore
  // swaps even without an explicit transpose_view.
  if (!require_canonical && call->args_.size() == 5 && slice_tile && slice_tile->dtype_ == DataType::FP32 &&
      memory_space.value_or(MemorySpace::Vec) == MemorySpace::Vec &&
      !tile_view_semantics::GetEffectiveTileLayout(*slice_tile).IsBoxed()) {
    const auto drop_dims = As<MakeTuple>(call->args_[4]);
    if (drop_dims && drop_dims->elements_.size() == 1) {
      const auto axis = As<ConstInt>(drop_dims->elements_[0]);
      if (axis && axis->value_ == 1) transposed = !transposed;
    }
  }
  return SliceInfo{base, off_row,        off_col,        memory_space, is_mat,
                   src,  source_off_row, source_off_col, transposed};
}

/// Rewrite-eligible slices only — the input to every canonicalization below.
std::optional<SliceInfo> ParseCanonicalSlice(const AssignStmtPtr& assign,
                                             const std::unordered_map<const Var*, SliceInfo>& known,
                                             const std::unordered_map<const Var*, ExprPtr>& known_consts) {
  return ParseSliceWindow(assign, known, known_consts, /*require_canonical=*/true);
}

/// Number of columns in one L0C fractal box (1024 B / 4 B per INT32|FP32 = 16x16).
constexpr int64_t kAccBlockCols = 16;

/// True when two tile types provably describe the *same window extent*: both
/// `TileType`, same rank, same element dtype, and every dimension a `ConstInt`
/// of the same value.
///
/// This is the side condition that makes operand resolution sound.  Landing in
/// a source's storage — which the registry predicates below establish — says
/// the two Vars name the same *bytes*; this says the extent the guard reads
/// off the operand's own `TileType` is still the extent of the window those
/// bytes form.  Together they are a proof, not a heuristic, and everything
/// unproven simply goes unrecorded (i.e. stays silent, as before):
///
///   * a shape-changing `tile.reshape` fails it, so the guard does not compare
///     a reshaped extent against the parent's rows;
///   * `tile.reinterpret_view` fails it on dtype — and the `kAccBlockCols` /
///     `kAccFractal` arithmetic downstream assumes a 4-byte accumulator element,
///     so a re-typed view must not inherit the window;
///   * `tile.transpose_view` swaps the trailing two extents, so it fails it for
///     every non-square window.  A *square* window does pass — and is harmless:
///     the transposed view spans the identical bytes with identical row and
///     column extents, so both the full-row-extent rule and the single-block
///     rule reach exactly the verdict they reach for the untransposed window;
///   * a symbolic extent fails it too (a `ConstInt` is required on both sides),
///     matching the guard's own refusal to reason about symbolic shapes.
///
/// Memory space is deliberately *not* compared: the verdict is derived from the
/// *parent* tile's space and the operand's extents, never from the operand's own
/// space — and the tile view ops legitimately deduce a result type that leaves
/// it unset for `InferTileMemorySpace` to fill in later.
bool NamesSameWindowExtent(const TileTypePtr& lhs, const TileTypePtr& rhs) {
  if (!lhs || !rhs) return false;
  if (lhs->dtype_ != rhs->dtype_) return false;
  if (lhs->shape_.size() != rhs->shape_.size()) return false;
  for (size_t i = 0; i < lhs->shape_.size(); ++i) {
    auto lhs_dim = As<ConstInt>(lhs->shape_[i]);
    auto rhs_dim = As<ConstInt>(rhs->shape_[i]);
    if (!lhs_dim || !rhs_dim || lhs_dim->value_ != rhs_dim->value_) return false;
  }
  return true;
}

/// The accumulator operand of `call` — the argument whose buffer the result
/// names.  Null when the call is not an accumulator op (or carries no Var there).
///
/// Asking `BuiltinWritebackArgIndex` — rather than naming `tile.matmul_acc` /
/// `tile.gemv_acc` / `tile.matmul_mx_acc` — is what lets the guard below cover
/// any future accumulator op for free.
VarPtr AccumulatorOperand(const CallPtr& call) {
  if (!call || !call->op_) return nullptr;
  auto declared = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
  if (!declared.has_value()) return nullptr;
  return AsVarLike(call->args_[*declared]);
}

/// The verdict itself: reject when a `view`-shaped destination inside the window
/// `window` is a *strided* window of a col-major (`Acc`) tile.  See the file
/// header for the full derivation; the short form is that the MAD writes its
/// `[m, n]` destination compactly from a bare pointer, so a window is only
/// representable when it spans the parent's full row extent or occupies a single
/// 16-column block.
///
/// The `col_major` + `kAccFractal` gate excludes the Vec-resident in-place ops
/// (`tile.scatter`, `tile.fillpad_inplace`), whose row-major counterpart of this
/// rule is handled by the rewrite paths above.
///
/// Split out of `CheckAccumulatorSliceContiguous` so the identical rule can be
/// applied to a destination reached by a second route: the loop back edge, where
/// a carried accumulator holds — from iteration 1 onward — the window the body's
/// trailing `pl.yield_` names rather than the initializer's.  `view` is passed
/// in rather than read off a Var because on that route the destination's extent
/// is the `IterArg`'s, not the yielded value's.
///
/// Silent on anything it cannot prove: a symbolic extent or a non-`Acc` layout
/// falls through untouched.  The guard exists to convert a known-wrong lowering
/// into a diagnostic, not to second-guess shapes it cannot evaluate — a false
/// rejection would break the *accepted* full-row-extent shape, which is
/// load-bearing.
///
/// Provisional: this rejects a shape the IR models correctly, purely because
/// pto-isa's MAD cannot write it (hw-native-sys/pto-isa#253).  Revisit when that
/// issue closes — if the intrinsic learns the destination stride, drop the
/// `view_rows != parent_rows` rejection below and keep only whatever the fixed
/// hardware still cannot express.
void CheckAccWindowContiguous(const CallPtr& call, const TileTypePtr& view, const SliceInfo& window) {
  if (!call || !call->op_ || !window.base) return;
  auto parent = As<TileType>(window.base->GetType());
  if (!view || !parent || view->shape_.size() != 2 || parent->shape_.size() != 2) return;

  // Only the col-major L0C orientation loses its stride at the MAD boundary.
  // Accept either statement of it: the memory space (set explicitly in tile
  // programming) or the block layout (which `tile.slice` inherits from source).
  const auto parent_view = tile_view_semantics::GetEffectiveTileView(*parent);
  const bool is_acc = parent->memory_space_.has_value() && *parent->memory_space_ == MemorySpace::Acc;
  if (!is_acc && parent_view.blayout != TileLayout::col_major) return;
  if (parent_view.fractal != tile_view_semantics::kAccFractal) return;

  auto view_rows = As<ConstInt>(view->shape_[0]);
  auto view_cols = As<ConstInt>(view->shape_[1]);
  auto parent_rows = As<ConstInt>(parent->shape_[0]);
  if (!view_rows || !view_cols || !parent_rows) return;

  if (view_rows->value_ == parent_rows->value_) return;  // spans the full row extent

  // A narrow window is safe only when it lies *inside* one 16-column block:
  // there is then no second block column for the MAD's compact write to
  // mis-stride. Width alone is not enough — a [16, 16] window at column offset
  // 8 of a [32, 32] accumulator straddles two blocks and corrupts the parent
  // exactly like a wider one. A dynamic offset cannot be proven and is
  // rejected rather than assumed.
  if (view_cols->value_ <= kAccBlockCols) {
    auto off_col = As<ConstInt>(window.off_col);
    if (off_col && off_col->value_ >= 0 &&
        off_col->value_ / kAccBlockCols == (off_col->value_ + view_cols->value_ - 1) / kAccBlockCols) {
      return;
    }
  }

  // The parent's column extent is only needed to describe the tile; keep it out
  // of the decision so a symbolic N is still rejected rather than dereferenced.
  auto parent_cols = As<ConstInt>(parent->shape_[1]);
  const std::string parent_cols_text = parent_cols ? std::to_string(parent_cols->value_) : std::string("?");

  // The column-packed replacement, spelled out only when the row split is a
  // whole number of windows — an unevenly divided or degenerate parent has no
  // single obvious rewrite, and a bogus suggestion is worse than none.
  std::string remedy;
  if (view_rows->value_ > 0 && parent_rows->value_ % view_rows->value_ == 0) {
    const int64_t packed_cols = (parent_rows->value_ / view_rows->value_) * view_cols->value_;
    const std::string rows_text = std::to_string(view_rows->value_);
    const std::string cols_text = std::to_string(view_cols->value_);
    remedy = " Pack the accumulator along columns rather than rows: allocate " + rows_text + "x" +
             std::to_string(packed_cols) + " and take tile.slice(acc, [" + rows_text + ", " + cols_text +
             "], [0, i * " + cols_text + "]) — the same L0C memory, addressed in the order the hardware " +
             "writes it.";
  }

  CHECK_SPAN(false, call->span_)
      << call->op_->name_ << ": the accumulator is a " << view_rows->value_ << "x" << view_cols->value_
      << " row window of a " << parent_rows->value_ << "x" << parent_cols_text
      << " Acc (L0C) tile, which is not contiguous in L0C's block layout and cannot be a matmul "
         "destination — the hardware MAD writes its result compactly and has no destination stride, "
         "so only the first "
      << kAccBlockCols << " columns of each row tile would be correct.\n"
      << "An accumulator window must either span every row of its parent tile, or be at most "
      << kAccBlockCols << " columns wide inside a single " << kAccBlockCols << "-column block." << remedy
      << "\n"
      // The window is not always spelled in the kernel, so the sentence above
      // must not be the only advice on offer — see
      // `docs/en/dev/passes/20-canonicalize_tile_slice.md`.
      << "Note: this window may not appear in the kernel source — a compiler pass can produce it. "
         "FlattenTileNdTo2D packs the pages of a batched accumulator along columns for exactly this "
         "reason, and rejects the batch shapes it cannot pack with its own diagnostic, so a "
         "batch_matmul_acc — or an ND matmul_acc, which lowers to one — no longer reaches this "
         "limit. If you did not write the tile.slice named above, the pass that produced it is "
         "handing the MAD a destination it cannot write; report it rather than reshaping your "
         "kernel around it.";
}

/// Reject a matmul accumulator that is a *strided* window of a col-major (`Acc`)
/// tile: resolve the call's declared in-place destination back to the window it
/// names, then apply `CheckAccWindowContiguous`.
///
/// `windows` maps a Var to the window it *names*, not just the windows produced
/// by a `tile.slice` — see `SliceCollector::BindWindowAlias` — so an accumulator
/// reached through a loop carry or a shape-preserving view op is checked exactly
/// like the slice result itself.  Because every recorded edge is geometry-
/// preserving, the destination's extent is still read from the operand's own
/// `TileType`.  An accumulator whose Var resolves to no recorded window falls
/// through untouched, i.e. stays silent.
///
/// `value` is the statement's call expression — an `AssignStmt`'s RHS or an
/// `EvalStmt`'s expression.  `As<Call>` is exact-kind, so a `Submit` is not
/// covered; `Submit` cannot occur here because the pass is gated to InCore
/// functions, whose bodies contain no task launches (see
/// `.claude/rules/pass-submit-awareness.md`).
void CheckAccumulatorSliceContiguous(const ExprPtr& value,
                                     const std::unordered_map<const Var*, SliceInfo>& windows) {
  auto call = As<Call>(value);
  auto acc = AccumulatorOperand(call);
  if (!acc) return;
  auto window = windows.find(acc.get());
  if (window == windows.end()) return;
  CheckAccWindowContiguous(call, As<TileType>(acc->GetType()), window->second);
}

/// True when `call` is a pure zero-copy buffer-aliasing view op other than
/// `tile.slice` (e.g. `tile.reshape`, `tile.reinterpret_view`,
/// `tile.transpose_view`, `tile.set_validshape`). Such views neither read nor
/// write elements and alias `args[0]`'s buffer, so materializing `args[0]` at
/// the view call would break aliasing for writes through the derived view.
bool IsPureBufferAliasingViewCall(const CallPtr& call) {
  if (!call || !call->op_ || IsOp(call, "tile.slice") || call->args_.empty()) return false;
  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(call->op_->name_)) return false;
  return op_predicates::IsBufferAliasingViewOp(call->op_->name_) &&
         registry.GetEntry(call->op_->name_).GetExecutionMemoryAccessEvidence() ==
             ExecutionMemoryAccessEvidence::NoAccess;
}

/// True when the active target supports Vec-to-Vec `pto.textract` for `dtype`.
/// Without a resolved backend, stay within the common A2/A3 + A5 TEXTRACT
/// element-type contract (`i8`/`f16`/`bf16`/`f32`).
bool SupportsVecTextract(DataType dtype) {
  const auto* ctx = PassContext::Current();
  const auto* backend =
      ctx ? ctx->TryGetBackend()
          : (backend::BackendConfig::IsConfigured() ? backend::BackendConfig::GetBackend() : nullptr);
  const auto* spec = backend ? backend->GetExtension<backend::AscendTargetSpec>() : nullptr;
  if (spec) return spec->memory.SupportsVecTextractDataType(dtype);
  return dtype == DataType::INT8 || dtype == DataType::FP16 || dtype == DataType::BF16 ||
         dtype == DataType::FP32;
}

/// Equal-width element type accepted by A2/A3 Vec `pto.textract`, used to
/// materialize unaligned integer Vec slices without invoking an unsupported
/// `i16`/`i32` textract.
std::optional<DataType> VecTextractCarrierDType(DataType dtype) {
  switch (dtype.GetBit()) {
    case 8:
      return DataType::INT8;
    case 16:
      return DataType::FP16;
    case 32:
      return DataType::FP32;
    default:
      return std::nullopt;
  }
}

/// Build a `MakeTuple` of shape dimensions, normalizing any non-index-like
/// `ConstInt` extent (e.g. `INT32`) to `INDEX` while preserving compile-time
/// constant representation and leaving already-index-like dims untouched.
MakeTuplePtr NormalizeStaticShapeTuple(const std::vector<ExprPtr>& shape, const Span& span) {
  std::vector<ExprPtr> normalized;
  normalized.reserve(shape.size());
  for (const auto& dim : shape) {
    auto scalar_type = As<ScalarType>(dim->GetType());
    if (scalar_type && scalar_type->dtype_.IsIndexLike()) {
      normalized.push_back(dim);
    } else if (auto c = As<ConstInt>(dim)) {
      normalized.push_back(std::make_shared<ConstInt>(c->value_, DataType::INDEX, dim->span_));
    } else {
      normalized.push_back(dim);
    }
  }
  return std::make_shared<MakeTuple>(std::move(normalized), span);
}

bool IsBridgedTensorRowQuant(const CallPtr& call) {
  return (IsOp(call, "tensor.quant") || IsOp(call, "tensor.dequant")) && As<TileType>(call->GetType());
}

bool UsesRowWiseCoefficients(const CallPtr& call) {
  return IsOp(call, "tile.quant") || IsOp(call, "tile.dequant") || IsBridgedTensorRowQuant(call);
}

/// Phase 1 — collect every canonical `tile.slice` definition in the function,
/// keyed by its result Var.  AssignStmts are visited in program order, so a
/// chained slice's source is always already recorded.
class SliceCollector : public IRVisitor {
 public:
  std::unordered_map<const Var*, SliceInfo> slices;
  // Non-canonical 4-arg full-rank non-transposed Vec tile.slice views (e.g.
  // valid_shape-narrowing slices) anchored on a root tile or tracked slice.
  std::unordered_map<const Var*, SliceInfo> non_canonical_slices;
  struct PlainSliceAliasInfo {
    VarPtr source;
    VarPtr slice_var;
    SliceInfo info;
    bool is_non_canonical = false;
  };
  // Plain SSA aliases (`a = s`) of tracked slices, preserving source, peeled
  // SliceInfo, and canonical/non-canonical provenance for chained slicing and
  // dead-view cleanup.
  std::unordered_map<const Var*, PlainSliceAliasInfo> plain_slice_aliases;
  struct ViewSliceAliasInfo {
    VarPtr source;      ///< Immediate source Var (slice, plain alias, or earlier view alias).
    VarPtr slice_var;   ///< Underlying tracked slice Var (in `slices` or `non_canonical_slices`).
    CallPtr view_call;  ///< Pure view Call (`tile.reshape`, ...), or nullptr for a plain alias of a view.
    SliceInfo info;     ///< Underlying slice's SliceInfo.
    bool is_non_canonical = false;
  };
  // Zero-copy buffer-aliasing views (`tile.reshape`, `tile.reinterpret_view`,
  // `tile.transpose_view`, `tile.set_validshape`) over tracked Vec slices (and
  // plain aliases thereof), kept zero-copy so writes through the view hit the
  // root while read consumers materialize the underlying slice and replay views.
  std::unordered_map<const Var*, ViewSliceAliasInfo> view_slice_aliases;
  std::vector<std::pair<const Var*, const Var*>> plain_alias_order;
  // Full-rank packed ND slices and their SSA or valid-shape aliases.
  std::unordered_map<const Var*, SliceInfo> packed_windows;
  std::unordered_map<const Var*, ExprPtr> scalar_defs;
  /// Which window each Var *names*, whether or not that Var is itself a
  /// `tile.slice` result.  Seeded from every `tile.slice`, canonical or not —
  /// `slices` drives the rewrites and is therefore restricted to the canonical
  /// 3-arg form, while the Acc safety check needs the physical base and offset
  /// of *any* window, since a slice carrying an explicit valid_shape reaches
  /// the MAD with exactly the same broken stride — and then extended along
  /// identity-preserving edges by `BindWindowAlias`.
  std::unordered_map<const Var*, SliceInfo> windows;
  // Metadata views that change how an accumulator column maps to storage.
  std::unordered_set<const Var*> reindexed_views;
  // A non-slice metadata view can also have a different native valid-shape
  // template from an allocation even when its logical geometry is identical.
  std::unordered_set<const Var*> coefficient_views;
  bool HasCoefficientOperands() const { return !coefficient_roots_.empty(); }
  void AddCoefficientRoot(const VarPtr& source) { coefficient_roots_.insert(source.get()); }
  /// Slice definitions considered for rewriting, in source-before-use order.
  std::vector<VarPtr> slice_order;
  /// Pure metadata view definitions considered for coefficient cleanup.
  std::vector<VarPtr> removable_view_order;

  /// Pure view ancestors of actual scale/offset operands. Only these may
  /// become dead when coefficient copies replace the views.
  std::unordered_set<const Var*> CoefficientViewChain() const {
    std::unordered_set<const Var*> chain;
    for (const auto* root : coefficient_roots_) {
      const Var* current = root;
      auto source = coefficient_view_sources_.find(current);
      while (source != coefficient_view_sources_.end() && chain.insert(current).second) {
        current = source->second;
        source = coefficient_view_sources_.find(current);
      }
    }
    return chain;
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (op && op->var_) {
      auto call = As<Call>(op->value_);
      if (UsesRowWiseCoefficients(call)) {
        for (size_t i = 1; i < call->args_.size(); ++i) {
          if (const auto coefficient = AsVarLike(call->args_[i])) {
            coefficient_roots_.insert(coefficient.get());
          }
        }
      }
      auto tile = As<TileType>(op->var_->GetType());
      if (tile && tile->dtype_ == DataType::FP32 && tile->shape_.size() == 2) {
        auto source = AsVarLike(op->value_);
        auto& registry = OpRegistry::GetInstance();
        if ((source && coefficient_views.count(source.get())) ||
            (call && call->op_ && registry.IsRegistered(call->op_->name_) &&
             op_predicates::OutputInheritsSourceBuffer(call->op_->name_) &&
             registry.GetEntry(call->op_->name_).GetExecutionMemoryAccessEvidence() ==
                 ExecutionMemoryAccessEvidence::NoAccess)) {
          coefficient_views.insert(op->var_.get());
          if (!source && call && !call->args_.empty()) source = AsVarLike(call->args_[0]);
          if (source) coefficient_view_sources_.emplace(op->var_.get(), source.get());
        }
      }
      if (As<ScalarType>(op->var_->GetType())) scalar_defs.emplace(op->var_.get(), op->value_);
      if (As<ConstInt>(op->value_)) {
        known_consts_.emplace(op->var_.get(), op->value_);
      } else if (auto source = AsVarLike(op->value_)) {
        auto it = known_consts_.find(source.get());
        if (it != known_consts_.end()) known_consts_.emplace(op->var_.get(), it->second);
      }
    }
    if (auto window = ParseSliceWindow(op, windows, known_consts_, /*require_canonical=*/false)) {
      windows.emplace(op->var_.get(), *window);
      const auto tile = As<TileType>(op->var_->GetType());
      if (tile && tile->dtype_.IsPackedFp4() && tile->shape_.size() == 2) {
        // Type deduction pads a rank-reduced result back to 2D. Its shape can
        // no longer describe the rows and columns addressed in the parent.
        const auto& args = As<Call>(op->value_)->args_;
        const auto drop_dims = args.size() == 5 ? As<MakeTuple>(args[4]) : nullptr;
        const bool full_rank = args.size() < 5 || (drop_dims && drop_dims->elements_.empty());
        const auto view = tile_view_semantics::GetEffectiveTileView(*tile);
        // A loop-carried window can change its base on the back edge.
        if (full_rank && TileLayoutSpec::From(view).IsND() &&
            (!windows.count(window->source.get()) || packed_windows.count(window->source.get()))) {
          packed_windows.emplace(op->var_.get(), *window);
        }
      }
    } else {
      RecordAliasedWindow(op);
    }
    if (op && op->var_ && !packed_windows.count(op->var_.get())) {
      if (auto alias_src = AsVarLike(op->value_)) {
        if (auto sit = slices.find(alias_src.get()); sit != slices.end()) {
          plain_slice_aliases.emplace(op->var_.get(),
                                      PlainSliceAliasInfo{alias_src, alias_src, sit->second, false});
          plain_alias_order.emplace_back(op->var_.get(), alias_src.get());
          slice_order.push_back(op->var_);
        } else if (auto ncit = non_canonical_slices.find(alias_src.get());
                   ncit != non_canonical_slices.end()) {
          plain_slice_aliases.emplace(op->var_.get(),
                                      PlainSliceAliasInfo{alias_src, alias_src, ncit->second, true});
          plain_alias_order.emplace_back(op->var_.get(), alias_src.get());
          slice_order.push_back(op->var_);
        } else if (auto ait = plain_slice_aliases.find(alias_src.get()); ait != plain_slice_aliases.end()) {
          plain_slice_aliases.emplace(op->var_.get(),
                                      PlainSliceAliasInfo{alias_src, ait->second.slice_var, ait->second.info,
                                                          ait->second.is_non_canonical});
          plain_alias_order.emplace_back(op->var_.get(), alias_src.get());
          slice_order.push_back(op->var_);
        } else if (auto vit = view_slice_aliases.find(alias_src.get()); vit != view_slice_aliases.end()) {
          view_slice_aliases.emplace(
              op->var_.get(), ViewSliceAliasInfo{alias_src, vit->second.slice_var, nullptr, vit->second.info,
                                                 vit->second.is_non_canonical});
          plain_alias_order.emplace_back(op->var_.get(), alias_src.get());
          slice_order.push_back(op->var_);
        }
      } else if (auto view_call = As<Call>(op->value_); IsPureBufferAliasingViewCall(view_call)) {
        auto view_src = AsVarLike(view_call->args_[0]);
        auto result_tile = As<TileType>(op->var_->GetType());
        const bool vec_result =
            result_tile && !result_tile->dtype_.IsPackedFp4() &&
            (!result_tile->memory_space_ || *result_tile->memory_space_ == MemorySpace::Vec);
        if (view_src && vec_result && !packed_windows.count(view_src.get())) {
          auto record_view = [&](const VarPtr& slice_var, const SliceInfo& info, bool is_non_canonical) {
            if (info.memory_space.has_value() && *info.memory_space != MemorySpace::Vec) return;
            view_slice_aliases.emplace(
                op->var_.get(), ViewSliceAliasInfo{view_src, slice_var, view_call, info, is_non_canonical});
            plain_alias_order.emplace_back(op->var_.get(), view_src.get());
            slice_order.push_back(op->var_);
          };
          if (auto sit = slices.find(view_src.get()); sit != slices.end()) {
            record_view(view_src, sit->second, false);
          } else if (auto ncit = non_canonical_slices.find(view_src.get());
                     ncit != non_canonical_slices.end()) {
            record_view(view_src, ncit->second, true);
          } else if (auto ait = plain_slice_aliases.find(view_src.get()); ait != plain_slice_aliases.end()) {
            record_view(ait->second.slice_var, ait->second.info, ait->second.is_non_canonical);
          } else if (auto vit = view_slice_aliases.find(view_src.get()); vit != view_slice_aliases.end()) {
            record_view(vit->second.slice_var, vit->second.info, vit->second.is_non_canonical);
          }
        }
      }
    }
    if (auto info = ParseCanonicalSlice(op, slices, known_consts_)) {
      const auto src_key = info->source.get();
      auto ait = plain_slice_aliases.find(src_key);
      const bool non_canonical_src = non_canonical_slices.count(src_key) ||
                                     (ait != plain_slice_aliases.end() && ait->second.is_non_canonical);
      if (!non_canonical_src) {
        if (ait != plain_slice_aliases.end()) {
          info->base = ait->second.info.base;
          info->off_row = MakeCanonicalIndexAdd(ait->second.info.off_row, info->source_off_row, op->span_);
          info->off_col = MakeCanonicalIndexAdd(ait->second.info.off_col, info->source_off_col, op->span_);
        }
        slices.emplace(op->var_.get(), *info);
        slice_order.push_back(op->var_);
        removable_view_order.push_back(op->var_);
        return;
      }
    }
    if (op && op->var_) {
      auto call = As<Call>(op->value_);
      const auto call_src = (call && !call->args_.empty()) ? AsVarLike(call->args_[0]) : nullptr;
      const bool non_canonical_src = call_src && (non_canonical_slices.count(call_src.get()) ||
                                                  (plain_slice_aliases.count(call_src.get()) &&
                                                   plain_slice_aliases.at(call_src.get()).is_non_canonical));
      const bool is_non_canonical_candidate =
          call && call->op_ && IsOp(call, "tile.slice") && !packed_windows.count(op->var_.get()) &&
          (call->args_.size() == 4 || (call->args_.size() == 3 && non_canonical_src));
      if (is_non_canonical_candidate) {
        if (auto direct = ParseSliceWindow(op, /*known=*/{}, known_consts_, /*require_canonical=*/false)) {
          const auto src_key = direct->source.get();
          bool skip_source = false;
          if (auto sit = slices.find(src_key); sit != slices.end()) {
            direct->base = sit->second.base;
            direct->off_row = MakeCanonicalIndexAdd(sit->second.off_row, direct->source_off_row, op->span_);
            direct->off_col = MakeCanonicalIndexAdd(sit->second.off_col, direct->source_off_col, op->span_);
          } else if (auto ncit = non_canonical_slices.find(src_key); ncit != non_canonical_slices.end()) {
            direct->base = ncit->second.base;
            direct->off_row = MakeCanonicalIndexAdd(ncit->second.off_row, direct->source_off_row, op->span_);
            direct->off_col = MakeCanonicalIndexAdd(ncit->second.off_col, direct->source_off_col, op->span_);
          } else if (auto ait = plain_slice_aliases.find(src_key); ait != plain_slice_aliases.end()) {
            direct->base = ait->second.info.base;
            direct->off_row =
                MakeCanonicalIndexAdd(ait->second.info.off_row, direct->source_off_row, op->span_);
            direct->off_col =
                MakeCanonicalIndexAdd(ait->second.info.off_col, direct->source_off_col, op->span_);
          } else if (auto wit = windows.find(src_key); wit != windows.end() && wit->second.transposed) {
            skip_source = true;
          }
          if (!skip_source && !direct->transposed) {
            const auto result_tile = As<TileType>(op->var_->GetType());
            const auto base_tile = direct->base ? As<TileType>(direct->base->GetType()) : nullptr;
            const bool vec_result = result_tile && result_tile->shape_.size() == 2 &&
                                    !result_tile->dtype_.IsPackedFp4() &&
                                    (!direct->memory_space || *direct->memory_space == MemorySpace::Vec);
            const bool vec_base =
                base_tile && base_tile->shape_.size() == 2 &&
                (!base_tile->memory_space_ || *base_tile->memory_space_ == MemorySpace::Vec);
            if (vec_result && vec_base) {
              non_canonical_slices.emplace(op->var_.get(), *direct);
              slice_order.push_back(op->var_);
            }
          }
        }
      }
    }
    if (packed_windows.count(op->var_.get())) slice_order.push_back(op->var_);
    if (packed_windows.count(op->var_.get()) || coefficient_views.count(op->var_.get())) {
      removable_view_order.push_back(op->var_);
    }
    RecordCarriedAccumulatorUse(op->value_);
    CheckAccumulatorSliceContiguous(op->value_, windows);
  }

  /// An accumulator op written as a bare statement (`pl.tile.matmul_acc(win, a,
  /// b)`) parses to an `EvalStmt`, not an `AssignStmt`.  It reaches the MAD with
  /// the same destination, so it must reach the same guard.
  void VisitStmt_(const EvalStmtPtr& op) override {
    if (!op) return;
    IRVisitor::VisitStmt_(op);
    RecordCarriedAccumulatorUse(op->expr_);
    CheckAccumulatorSliceContiguous(op->expr_, windows);
  }

  /// Loop-carried windows, forward edge: bind an `IterArg` to the window its
  /// *initializer* names.  `IRVisitor::VisitLoopStmt_`
  /// visits `iter_args_` before `body_`, so this fires before any in-body use of
  /// the carried Var — which is exactly the confirmed defect (a window hoisted
  /// out of the K loop).
  void VisitExpr_(const IterArgPtr& op) override {
    if (!op) return;
    BindControlFlowWindow(op, op->initValue_);
    IRVisitor::VisitExpr_(op);
  }

  /// The loop's two remaining edges, both resolvable only once the body has been
  /// visited and every in-body definition is in `windows`.
  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    if (!op) return;
    IRVisitor::VisitLoopStmt_(op);
    // A while trip count cannot prove that the back edge executes.
    auto for_stmt = As<ForStmt>(op);
    ResolveLoopEdges(op->iter_args_, op->body_, op->return_vars_, for_stmt && RunsAtLeastTwice(for_stmt));
  }

  /// An if-merge names a single window only when *both* arms yield that same
  /// window; anything else stays unbound, i.e. silent.
  void VisitStmt_(const IfStmtPtr& op) override {
    if (!op) return;
    IRVisitor::VisitStmt_(op);
    if (op->return_vars_.empty() || !op->HasElse()) return;
    auto then_yield = op->then_body_;
    auto else_yield = op->else_body_;
    if (!then_yield || !else_yield) return;
    if (then_yield->yield_values_.size() != op->return_vars_.size()) return;
    if (else_yield->yield_values_.size() != op->return_vars_.size()) return;
    for (size_t i = 0; i < op->return_vars_.size(); ++i) {
      const SliceInfo* then_window = LookupWindow(then_yield->yield_values_[i]);
      const SliceInfo* else_window = LookupWindow(else_yield->yield_values_[i]);
      if (!then_window || !else_window || !SameWindow(*then_window, *else_window)) continue;
      BindControlFlowWindow(op->return_vars_[i], then_yield->yield_values_[i]);
    }
  }

 private:
  /// The two loop edges that only become resolvable after the body is visited.
  ///
  /// **Back edge (a correctness check, not a binding).**  A carried accumulator
  /// holds the initializer's window on iteration 0 — covered by
  /// `VisitExpr_(IterArgPtr)` — but from iteration 1 onward it holds whatever
  /// the trailing `pl.yield_` names, and the MAD writes *that* window on every
  /// remaining step.  So the yielded window is checked against the same rule,
  /// with the destination extent taken from the `IterArg` (the type the loop
  /// gives the carry).  It is checked, not recorded: a Var cannot name two
  /// windows, and recording either one would make the *other* iteration's
  /// destination invisible.
  ///
  /// The check is scoped to carries that are actually accumulator destinations
  /// (`carried_acc_uses_`), so a carry the body only reads is never rejected for
  /// a shape no MAD ever writes.  The canonical carry —
  /// `yield matmul_acc(iter_arg, ...)` — resolves straight back to the
  /// initializer's window and therefore re-reaches the verdict the body already
  /// passed, so this costs nothing on the shapes the pipeline generates.
  ///
  /// `back_edge_taken` gates it: a loop that provably runs at most once never
  /// feeds the yielded value back, so checking it there would reject a shape no
  /// MAD ever writes.  Unprovable trip counts (symbolic bounds, `while`) count
  /// as not taken — silence, as everywhere else in this guard.
  ///
  /// **Exit edge.**  `return_vars_[i]` takes the final value yielded for
  /// `iter_args_[i]` — or, on a zero-trip loop, the initializer.  It is bound
  /// only when those two agree on the window, which is the canonical carry
  /// (`yield matmul_acc(iter_arg, ...)`, and the plain `yield iter_arg`); the
  /// binding is then exact whatever the trip count. That keeps an accumulator
  /// consumed *after* the loop (`settled = pl.yield_(...)` then
  /// `matmul_acc(settled, ...)`) resolvable, without ever recording a window one
  /// path does not name — which matters because `windows` also feeds
  /// `ParseSliceWindow`'s chained-slice offset arithmetic.
  ///
  /// Both are single hash lookups over the map already built — no fixpoint, and
  /// the back edge is never traversed as a *binding* edge, so `windows` stays
  /// acyclic and the sweep stays O(N).
  void ResolveLoopEdges(const std::vector<IterArgPtr>& iter_args, const ControlFlowBodyPtr& body,
                        const std::vector<VarPtr>& return_vars, bool back_edge_taken) {
    const auto& yield = body;
    if (!yield || yield->yield_values_.size() != iter_args.size()) return;
    for (size_t i = 0; i < iter_args.size(); ++i) {
      const auto& iter_arg = iter_args[i];
      if (!iter_arg) continue;
      const SliceInfo* carried = LookupWindow(yield->yield_values_[i]);
      if (back_edge_taken && carried) {
        auto used = carried_acc_uses_.find(iter_arg.get());
        if (used != carried_acc_uses_.end()) {
          CheckAccWindowContiguous(used->second, As<TileType>(iter_arg->GetType()), *carried);
        }
      }
      const SliceInfo* initial = LookupWindow(iter_arg);
      if (i < return_vars.size() && carried && initial && SameWindow(*carried, *initial)) {
        BindControlFlowWindow(return_vars[i], yield->yield_values_[i]);
      }
    }
  }

  /// True when the loop provably runs at least twice, i.e. the value its body
  /// yields really does become a later iteration's carry.  Anything unprovable
  /// — a symbolic bound, a non-positive step — answers false.
  static bool RunsAtLeastTwice(const ForStmtPtr& op) {
    auto start = As<ConstInt>(op->start_);
    auto stop = As<ConstInt>(op->stop_);
    auto step = As<ConstInt>(op->step_);
    if (!start || !stop || !step || step->value_ <= 0) return false;
    return start->value_ + step->value_ < stop->value_;
  }

  /// The window `expr` names, or null when it names none.
  const SliceInfo* LookupWindow(const ExprPtr& expr) const {
    auto var = AsVarLike(expr);
    if (!var) return nullptr;
    auto it = windows.find(var.get());
    return it == windows.end() ? nullptr : &it->second;
  }

  /// True when two windows provably describe the same bytes: same parent Var and
  /// the same offsets, either as identical expressions or as equal `ConstInt`s.
  static bool SameWindow(const SliceInfo& lhs, const SliceInfo& rhs) {
    if (lhs.base.get() != rhs.base.get() || lhs.transposed != rhs.transposed) return false;
    return SameOffset(lhs.off_row, rhs.off_row) && SameOffset(lhs.off_col, rhs.off_col);
  }

  static bool SameOffset(const ExprPtr& lhs, const ExprPtr& rhs) {
    if (lhs.get() == rhs.get()) return true;
    auto lhs_const = As<ConstInt>(lhs);
    auto rhs_const = As<ConstInt>(rhs);
    return lhs_const && rhs_const && lhs_const->value_ == rhs_const->value_;
  }

  /// Remember the first accumulator op whose destination is a loop carry, so
  /// `ResolveLoopEdges` knows which carries the MAD actually writes.  Only
  /// `IterArg` destinations are recorded — every other destination is already
  /// checked where it is used.
  void RecordCarriedAccumulatorUse(const ExprPtr& value) {
    auto call = As<Call>(value);
    auto acc = AccumulatorOperand(call);
    if (!acc || !As<IterArg>(acc)) return;
    carried_acc_uses_.emplace(acc.get(), call);
  }

  /// A Vec FP32 control-flow value names its current carried/merged storage,
  /// not necessarily the initializer's parent on later iterations. Keep the
  /// original window relation for the Acc guard, but anchor coefficient
  /// coordinates at the control-flow value itself.
  void BindControlFlowWindow(const VarPtr& target, const ExprPtr& source) {
    const auto type = As<TileType>(target->GetType());
    const auto source_var = AsVarLike(source);
    if (type && source_var && type->dtype_ == DataType::FP32 && type->shape_.size() == 2 &&
        type->memory_space_.value_or(MemorySpace::Vec) == MemorySpace::Vec &&
        !tile_view_semantics::GetEffectiveTileLayout(*type).IsBoxed() &&
        (windows.count(source_var.get()) || coefficient_views.count(source_var.get())) &&
        (!windows.count(source_var.get()) ||
         windows.at(source_var.get()).memory_space.value_or(MemorySpace::Vec) == MemorySpace::Vec)) {
      const auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, target->span_);
      windows.emplace(target.get(),
                      SliceInfo{target, zero, zero, MemorySpace::Vec, false, target, zero, zero, false});
      coefficient_views.insert(target.get());
      coefficient_view_sources_.emplace(target.get(), source_var.get());
      return;
    }
    BindWindowAlias(target, source);
  }

  /// Record `target` as naming the same window as `source`, when both provably
  /// describe the same window extent.  Unproven edges are simply not recorded.
  void BindWindowAlias(const VarPtr& target, const ExprPtr& source, bool preserves_packed_view = false,
                       bool swaps_axes = false) {
    if (!target) return;
    auto source_var = AsVarLike(source);  // matches Var AND IterArg
    if (!source_var) return;
    auto it = windows.find(source_var.get());
    if (it == windows.end()) return;
    auto target_type = As<TileType>(target->GetType());
    auto source_type = As<TileType>(source_var->GetType());
    // The accumulator guard keeps its existing identity-preserving scope.
    // A flat FP32 Vec transpose may also name a coefficient window with
    // reversed coordinates, including a non-square window.
    const bool coefficient_transpose =
        swaps_axes && target_type && source_type && target_type->dtype_ == DataType::FP32 &&
        source_type->dtype_ == DataType::FP32 && target_type->shape_.size() == 2 &&
        source_type->shape_.size() == 2 &&
        it->second.memory_space.value_or(MemorySpace::Vec) == MemorySpace::Vec &&
        !tile_view_semantics::GetEffectiveTileLayout(*source_type).IsBoxed() &&
        AreExprsEqual(target_type->shape_[0], source_type->shape_[1]) &&
        AreExprsEqual(target_type->shape_[1], source_type->shape_[0]);
    if (!coefficient_transpose && !NamesSameWindowExtent(target_type, source_type)) {
      return;
    }
    // Copy before inserting: the insert may rehash `windows`, and taking the
    // value by copy keeps this independent of that.
    SliceInfo source_window = it->second;
    if (coefficient_transpose) source_window.transposed = !source_window.transposed;
    windows.emplace(target.get(), source_window);
    if (preserves_packed_view && packed_windows.count(source_var.get())) {
      packed_windows.emplace(target.get(), source_window);
    }
  }

  /// A definition that is not itself a `tile.slice` but still binds a fresh SSA
  /// name to a window's storage:
  ///
  ///   * a plain SSA alias `v = w` (ConvertToSSA and Simplify both leave these
  ///     in place);
  ///   * a call whose output lands in a source operand's storage rather than a
  ///     buffer of its own — a buffer-aliasing view op (`tile.reshape`,
  ///     `tile.set_validshape`, ...) or an in-place / accumulate op
  ///     (`tile.matmul_acc`, so a chained accumulation stays checked).
  ///
  /// The relation is read from the op registry via
  /// `op_predicates::OutputInheritsSourceBuffer`, so a newly added in-place or
  /// view op is covered without editing this pass — and `tile.transpose` /
  /// `tile.extract`, which permute or copy into a *fresh* buffer, are excluded
  /// for the right reason rather than by name.  An in-place op names its source
  /// through the registry's declared index; a view op declares no index, and
  /// every inherit-input view in the registry takes its source as argument 0.
  void RecordAliasedWindow(const AssignStmtPtr& op) {
    if (!op || !op->var_) return;
    if (AsVarLike(op->value_)) {
      BindWindowAlias(op->var_, op->value_, /*preserves_packed_view=*/true);
      return;
    }
    auto call = As<Call>(op->value_);
    if (!call || !call->op_) return;
    // A `tile.slice` that ParseSliceWindow could not read (no 2-element offset
    // tuple, or fewer than 3 args) carries an offset this pass cannot prove.
    // It is an inherit-input view op, so it would otherwise fall through below
    // and inherit its *source's* window — silently dropping that offset.
    if (IsOp(call, "tile.slice")) return;
    if (!op_predicates::OutputInheritsSourceBuffer(call->op_->name_)) return;
    size_t source_index = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size()).value_or(0);
    if (source_index >= call->args_.size()) return;
    auto source_type = As<TileType>(call->args_[source_index]->GetType());
    bool swaps_axes = IsOp(call, "tile.transpose_view");
    if (source_type && (!source_type->memory_space_ || source_type->memory_space_ == MemorySpace::Acc) &&
        (swaps_axes || !NamesSameWindowExtent(As<TileType>(op->var_->GetType()), source_type))) {
      reindexed_views.insert(op->var_.get());
    }
    if (IsOp(call, "tile.reshape")) {
      if (source_type && source_type->shape_.size() == 2) {
        auto rows = As<ConstInt>(source_type->shape_[0]);
        auto cols = As<ConstInt>(source_type->shape_[1]);
        swaps_axes = (rows && rows->value_ == 1) || (cols && cols->value_ == 1);
      }
    }
    BindWindowAlias(op->var_, call->args_[source_index], IsOp(call, "tile.set_validshape"), swaps_axes);
  }

  // Convert direct ConstInt SSA definitions (and their plain aliases) back to
  // constants before alignment analysis. ConvertToSSA commonly introduces
  // such Vars for literal slice offsets; treating them as dynamic causes
  // unnecessary Vec-to-Vec extracts even when the address is provably aligned.
  std::unordered_map<const Var*, ExprPtr> known_consts_;
  std::unordered_map<const Var*, const Var*> coefficient_view_sources_;
  std::unordered_set<const Var*> coefficient_roots_;

  /// Loop carries the body uses as an accumulator destination, mapped to the
  /// first such call — the site `ResolveLoopEdges` blames when the loop's back
  /// edge feeds that carry a window the MAD cannot write.
  std::unordered_map<const Var*, CallPtr> carried_acc_uses_;
};

/// True for the col-expand ops whose `pto.*` lowering materializes a subview
/// operand via the lazy `pto.textract` path (pto_ops_common.cpp).  Must mirror
/// the materializing set in `MakeNaryCodegenPTO` exactly (#1640).
bool IsColExpandMaterializingOp(const OpPtr& op) {
  return IsOp(op, "tile.col_expand_mul") || IsOp(op, "tile.col_expand_add") ||
         IsOp(op, "tile.col_expand_div") || IsOp(op, "tile.col_expand_sub") ||
         IsOp(op, "tile.col_expand_max") || IsOp(op, "tile.col_expand_min") ||
         IsOp(op, "tile.col_expand_expdif");
}

/// True when `call` writes to operand `arg_idx` in a caller-observable way
/// (excluding compiler scratch workspace args). Used both to track written
/// storage and to prevent consumer-site materialization from replacing a write
/// destination with a detached copy.
bool CallWritesObservableOperand(const CallPtr& call, size_t arg_idx) {
  if (!call || !call->op_) return false;
  auto& registry = OpRegistry::GetInstance();
  if (!registry.IsRegistered(call->op_->name_)) {
    // A user function or an unregistered op: nothing says which operands it
    // writes, so assume all of them.
    return true;
  }
  const auto writeback = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
  if (writeback.has_value() && *writeback == arg_idx) return true;
  const auto& entry = registry.GetEntry(call->op_->name_);
  if (entry.IsWorkspaceArg(arg_idx)) return false;
  auto kind = entry.GetLaneInvariantArgKind(arg_idx);
  const bool writes = entry.GetIRStage() == OpIRStage::Functional &&
                      ArgEffectWrites(entry.GetArgEffect(arg_idx, call->kwargs_));
  return writes || (kind.has_value() && *kind != LaneInvariantArg::IndexAddressedSource);
}

/// Phase 1b — the facts that decide whether a Vec slice can be materialized
/// where it is *defined* rather than where it is consumed: which consumers
/// would materialize it, and whether the storage it names can change between
/// the two sites.
///
/// A `tile.slice` is a view, so a consumer reads the source as it is at the
/// consumer.  A `tile.extract` placed at the definition reads it at the
/// definition instead.  The two agree unless something writes that storage in
/// between, so a slice qualifies only when *nothing in the function* writes
/// any Var sharing its storage.  Storage sharing is an equivalence relation
/// built with union-find over the edges that bind a Var to existing storage —
/// a plain alias, an output that inherits its source buffer (views, in-place
/// ops), and loop / if merges. A write is a declared argument effect or
/// writeback operand, declared hardware scratch, an absolute-indexed
/// destination, or a tile operand of a call the registry cannot describe. Whole-function rather than
/// between-site analysis keeps the sweep O(N α(N)); it can only decline a
/// placement, never admit a wrong one.
class SliceStorageAnalysis : public IRVisitor {
 public:
  SliceStorageAnalysis() = default;

  /// How a Var is consumed, restricted to what CanonicalizeMutator materializes.
  struct Uses {
    bool col_expand = false;   ///< Operand of a lazily materializing `tile.col_expand_*`.
    bool vec_operand = false;  ///< Call operand, yield value, loop initializer, or plain-alias source.
  };

  const Uses* FindUses(const Var* var) const {
    auto it = uses_.find(var);
    return it == uses_.end() ? nullptr : &it->second;
  }

  const std::vector<CallPtr>& PeerWritebacks() const { return peer_writebacks_; }

  const std::vector<const Var*>* FindAliasSources(const Var* var) const {
    const auto it = alias_sources_.find(var);
    return it == alias_sources_.end() ? nullptr : &it->second;
  }

  /// True when some write in the function may land in `var`'s storage.
  bool MayBeWritten(const Var* var) const {
    if (!written_roots_resolved_) {
      for (const auto* written : written_) written_roots_.insert(Find(written));
      written_roots_resolved_ = true;
    }
    return written_roots_.count(Find(var)) != 0;
  }

  /// Propagate consumer use flags back across plain SSA alias edges (`a = s`)
  /// in a single O(N) reverse-order sweep so immutable slices consumed only via
  /// aliases still qualify for definition-site materialization.
  void PropagatePlainAliasUses(const std::vector<std::pair<const Var*, const Var*>>& alias_order) {
    for (auto it = alias_order.rbegin(); it != alias_order.rend(); ++it) {
      auto uit = uses_.find(it->first);
      if (uit == uses_.end()) continue;
      auto& src_uses = uses_[it->second];
      src_uses.vec_operand |= uit->second.vec_operand;
      src_uses.col_expand |= uit->second.col_expand;
    }
  }

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    if (!op || !op->var_) return;
    if (auto call = As<Call>(op->value_)) {
      RecordCall(call, op->var_);
    } else if (auto source = AsVarLike(op->value_)) {
      RecordUse(source.get(), /*col_expand=*/false);
      Union(op->var_, source);
    } else if (auto tuple = As<MakeTuple>(op->value_)) {
      for (const auto& element : tuple->elements_) Union(op->var_, element);
    } else if (auto item = As<TupleGetItemExpr>(op->value_)) {
      Union(op->var_, item->tuple_);
    }
    IRVisitor::VisitStmt_(op);
  }

  void VisitStmt_(const EvalStmtPtr& op) override {
    if (!op) return;
    if (auto call = As<Call>(op->expr_)) RecordCall(call, nullptr);
    IRVisitor::VisitStmt_(op);
  }

  void VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    VisitStmt(op->stmts_);
    if (op->yield_values_.empty()) return;
    if (!op) return;
    for (const auto& value : op->yield_values_) {
      if (auto var = AsVarLike(value)) RecordUse(var.get(), /*col_expand=*/false);
    }
    for (const auto& value : op->yield_values_) VisitExpr(value);
  }

  void VisitLoopStmt_(const LoopStmtPtr& op) override {
    if (!op) return;
    RecordLoopEdges(op->iter_args_, op->body_, op->return_vars_);
    IRVisitor::VisitLoopStmt_(op);
  }

  void VisitStmt_(const IfStmtPtr& op) override {
    if (!op) return;
    op->ForEachBody([&](const ControlFlowBodyPtr& body) { RecordMergeEdges(body, op->return_vars_); });
    IRVisitor::VisitStmt_(op);
  }

 private:
  void RecordUse(const Var* var, bool col_expand) {
    if (!var) return;
    auto& uses = uses_[var];
    uses.vec_operand = true;
    uses.col_expand |= col_expand;
  }

  void RecordCall(const CallPtr& call, const VarPtr& result) {
    if (!call || !call->op_) return;
    // Mirror CanonicalizeMutator's consumer rewrites: a tile.slice operand is
    // peeled, a tile.extract operand is folded, pure buffer-aliasing views
    // propagate provenance to actual read consumers, and observable write
    // destinations are never materialized into detached copies.
    if (!IsOp(call, "tile.slice") && !IsOp(call, "tile.extract") && !IsPureBufferAliasingViewCall(call)) {
      const bool col_expand = IsColExpandMaterializingOp(call->op_) && call->args_.size() == 2;
      for (size_t i = 0; i < call->args_.size(); ++i) {
        if (CallWritesObservableOperand(call, i)) continue;
        if (auto var = AsVarLike(call->args_[i])) RecordUse(var.get(), col_expand);
      }
    }

    auto& registry = OpRegistry::GetInstance();
    if (!registry.IsRegistered(call->op_->name_)) {
      // A user function or an unregistered op: nothing says which operands it
      // writes, so assume all of them.
      for (const auto& arg : call->args_) MarkWritten(arg);
      return;
    }
    const auto writeback = op_predicates::BuiltinWritebackArgIndex(call->op_, call->args_.size());
    if (writeback.has_value()) MarkWritten(call->args_[*writeback]);
    const auto& entry = registry.GetEntry(call->op_->name_);
    for (size_t i = 0; i < call->args_.size(); ++i) {
      auto kind = entry.GetLaneInvariantArgKind(i);
      const bool writes = entry.GetIRStage() == OpIRStage::Functional &&
                          ArgEffectWrites(entry.GetArgEffect(i, call->kwargs_));
      if (writes || (kind.has_value() && *kind != LaneInvariantArg::IndexAddressedSource)) {
        MarkWritten(call->args_[i]);
      }
    }
    if (IsOp(call, "tile.tpush_to_aiv_direct")) {
      peer_writebacks_.push_back(call);
    }
    // `tile.write` mutates its destination tile in place and aliases its SSA
    // result to `args[0]` in codegen even though its registry entry does not
    // declare `OutputInheritsSourceBuffer`. Union result and destination so a
    // slice of a `tile.write` result sees writes to the underlying tile.
    if (result && !call->args_.empty() &&
        (op_predicates::OutputInheritsSourceBuffer(call->op_->name_) || IsOp(call, "tile.write"))) {
      const size_t source_index = writeback.value_or(0);
      if (source_index < call->args_.size()) Union(result, call->args_[source_index]);
    }
  }

  /// A loop IterArg names its initializer's storage on entry and its yielded
  /// value's on every later trip. The loop result can name either one.
  void RecordLoopEdges(const std::vector<IterArgPtr>& iter_args, const ControlFlowBodyPtr& body,
                       const std::vector<VarPtr>& return_vars) {
    for (size_t i = 0; i < iter_args.size(); ++i) {
      const auto& iter_arg = iter_args[i];
      if (!iter_arg) continue;
      if (auto init = AsVarLike(iter_arg->initValue_)) RecordUse(init.get(), /*col_expand=*/false);
      Union(iter_arg, iter_arg->initValue_);
      if (i < return_vars.size()) Union(return_vars[i], iter_arg);
    }
    const auto& yield = body;
    if (!yield) return;
    for (size_t i = 0; i < yield->yield_values_.size(); ++i) {
      if (i < iter_args.size() && iter_args[i]) Union(iter_args[i], yield->yield_values_[i]);
    }
  }

  void RecordMergeEdges(const ControlFlowBodyPtr& body, const std::vector<VarPtr>& return_vars) {
    const auto& yield = body;
    if (!yield) return;
    for (size_t i = 0; i < yield->yield_values_.size() && i < return_vars.size(); ++i) {
      Union(return_vars[i], yield->yield_values_[i]);
    }
  }

  void MarkWritten(const ExprPtr& expr) {
    if (auto var = AsVarLike(expr)) written_.push_back(var.get());
  }

  const Var* Find(const Var* var) const {
    const Var* root = var;
    for (auto it = parent_.find(root); it != parent_.end() && it->second != root; it = parent_.find(root)) {
      root = it->second;
    }
    while (var != root) {  // path compression
      auto it = parent_.find(var);
      const Var* next = it->second;
      it->second = root;
      var = next;
    }
    return root;
  }

  void Union(const ExprPtr& lhs, const ExprPtr& rhs) {
    auto lhs_var = AsVarLike(lhs);
    auto rhs_var = AsVarLike(rhs);
    if (!lhs_var || !rhs_var || lhs_var.get() == rhs_var.get()) return;
    // Track directional provenance as well as shared storage. Other views of
    // the same allocation need not feed the writeback destination.
    if (As<TileType>(lhs_var->GetType()) || As<TupleType>(lhs_var->GetType())) {
      alias_sources_[lhs_var.get()].push_back(rhs_var.get());
    }
    const Var* lhs_root = Find(lhs_var.get());
    const Var* rhs_root = Find(rhs_var.get());
    if (lhs_root != rhs_root) parent_[lhs_root] = rhs_root;
  }

  std::unordered_map<const Var*, Uses> uses_;
  std::unordered_map<const Var*, std::vector<const Var*>> alias_sources_;
  std::vector<CallPtr> peer_writebacks_;
  mutable std::unordered_map<const Var*, const Var*> parent_;
  std::vector<const Var*> written_;
  mutable std::unordered_set<const Var*> written_roots_;
  mutable bool written_roots_resolved_ = false;
};

VarPtr CopyCoefficientColumn(const VarPtr& operand, const ExprPtr& base, const ExprPtr& row_offset,
                             const ExprPtr& col_offset, bool transposed, const ExprPtr& shape,
                             std::vector<StmtPtr>& stmts, const Span& span, bool force_vec) {
  auto& registry = OpRegistry::GetInstance();
  const auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
  const auto one = std::make_shared<ConstInt>(1, DataType::INDEX, span);
  const auto valid = GetValidShape(As<TileType>(operand->GetType()));
  const auto base_type = As<TileType>(base->GetType());
  const auto base_view = tile_view_semantics::GetEffectiveTileView(*base_type);
  std::vector<std::pair<std::string, std::any>> kwargs{{"dtype", DataType::FP32}};
  if (force_vec) kwargs.emplace_back("target_memory", MemorySpace::Vec);
  auto allocate = registry.Create("tile.create", {shape}, kwargs, span);
  auto dest = std::make_shared<Var>(operand->name_hint_ + "_row_coeff", allocate->GetType(), span);
  stmts.push_back(std::make_shared<AssignStmt>(dest, allocate, span));

  auto row = std::make_shared<Var>(operand->name_hint_ + "_coeff_row",
                                   std::make_shared<ScalarType>(DataType::INDEX), span);
  const ExprPtr row_index = row;
  const ExprPtr column_index = zero;
  auto input_row = MakeCanonicalIndexAdd(transposed ? column_index : row_index, row_offset, span);
  auto input_col = MakeCanonicalIndexAdd(transposed ? row_index : column_index, col_offset, span);
  std::vector<ExprPtr> indices{input_row, input_col};
  if (base_view.blayout == TileLayout::col_major) {
    auto flat = MakeAdd(MakeMul(input_col, base_type->shape_[0], span), input_row, span);
    // tile.read takes rank-matched indices and codegen linearizes them
    // in row-major order; convert the physical column-major offset.
    indices = {MakeFloorDiv(flat, base_type->shape_[1], span),
               MakeFloorMod(flat, base_type->shape_[1], span)};
  }
  auto read_index = std::make_shared<MakeTuple>(indices, span);
  auto read = registry.Create("tile.read", {base, read_index}, span);
  auto value = std::make_shared<Var>(operand->name_hint_ + "_coeff_value", read->GetType(), span);
  auto write_index = std::make_shared<MakeTuple>(std::vector<ExprPtr>{row, zero}, span);
  auto write = registry.Create("tile.write", {dest, write_index, value}, span);
  auto body =
      std::make_shared<ControlFlowBody>(std::vector<StmtPtr>{std::make_shared<AssignStmt>(value, read, span),
                                                             std::make_shared<EvalStmt>(write, span)},
                                        std::vector<ExprPtr>{}, span);
  stmts.push_back(std::make_shared<ForStmt>(row, zero, valid[0], one, std::vector<IterArgPtr>{}, body,
                                            std::vector<VarPtr>{}, span));
  if (tile_view_semantics::ShapeExprListsEquivalent(As<MakeTuple>(shape)->elements_, valid)) return dest;
  auto set_valid = registry.Create("tile.set_validshape", {dest, valid[0], one}, span);
  auto normalized = std::make_shared<Var>(operand->name_hint_ + "_coeff_valid", set_valid->GetType(), span);
  stmts.push_back(std::make_shared<AssignStmt>(normalized, set_valid, span));
  return normalized;
}

/// Normalize metadata-backed row-wise coefficients before any generic
/// slice materialization. The native instruction needs a shared descriptor,
/// while the coefficient values belong to the original view's coordinates.
class RowWiseCoefficientMutator : public IRMutator {
 public:
  explicit RowWiseCoefficientMutator(const SliceCollector& collector,
                                     const std::unordered_map<const Var*, VarPtr>* column_copies = nullptr)
      : column_copies_(column_copies),
        windows_(collector.windows),
        coefficient_views_(collector.coefficient_views),
        coefficient_chain_(collector.CoefficientViewChain()) {}

  StmtPtr PrepareReturns(const StmtPtr& body, std::vector<ExprPtr>& values) {
    std::vector<StmtPtr> stmts{body};
    std::unordered_map<const Var*, VarPtr> copied;
    for (auto& value : values) {
      const auto var = AsVarLike(value);
      if (!var || !coefficient_chain_.count(var.get())) continue;
      const auto tile = As<TileType>(var->GetType());
      if (!tile) continue;
      const auto capacity = tile_conversion_utils::Fp32ColumnCapacity(tile->shape_, tile->dtype_);
      if (!capacity) continue;
      auto [result, inserted] = copied.try_emplace(var.get());
      if (inserted) {
        // Read the live view at function exit, after any intervening writes.
        // TSTORE needs a dense, block-aligned column even for a strided view.
        const auto padded = std::make_shared<ConstInt>(*capacity, DataType::INDEX, var->span_);
        const auto shape = tile_conversion_utils::MakeShapeTuple({padded, tile->shape_[1]}, var->span_);
        result->second = CopyCoefficient(var, var, shape, stmts, var->span_);
      }
      value = result->second;
    }
    return stmts.size() == 1 ? body : SeqStmts::Flatten(std::move(stmts), body->span_);
  }

 protected:
  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (column_copies_) {
      const auto copy = column_copies_->find(op->var_.get());
      if (copy != column_copies_->end()) {
        const auto& span = op->span_;
        const auto shape =
            tile_conversion_utils::MakeShapeTuple(As<TileType>(op->var_->GetType())->shape_, span);
        std::vector<StmtPtr> stmts;
        const auto packed =
            CopyCoefficient(copy->second, AsVarLike(VisitExpr(copy->second)), shape, stmts, span);
        stmts.push_back(std::make_shared<AssignStmt>(op->var_, packed, span));
        return SeqStmts::Flatten(std::move(stmts), span);
      }
    }
    auto base = IRMutator::VisitStmt_(op);
    auto assign = As<AssignStmt>(base);
    auto call = assign ? As<Call>(assign->value_) : nullptr;
    if (!UsesRowWiseCoefficients(call)) return base;
    std::vector<StmtPtr> copies;
    std::vector<ExprPtr> args = call->args_;
    const bool tensor = IsBridgedTensorRowQuant(call);
    const bool normalized = NormalizeCoefficients(As<Call>(op->value_), copies, args, tensor);
    if (!tensor && !normalized) return base;
    auto result = MutableCopy(assign);
    auto name = call->op_->name_;
    if (tensor) name = IsOp(call, "tensor.quant") ? "tile.quant" : "tile.dequant";
    result->value_ = OpRegistry::GetInstance().Create(name, args, call->kwargs_, call->span_);
    copies.push_back(result);
    return SeqStmts::Flatten(std::move(copies), assign->span_);
  }

 private:
  /// A coefficient subview can have a parent's row pitch or a different native
  /// valid-shape template. Copy the scale and optional offset into aligned column tiles so
  /// TQUANT and TDEQUANT receive one native coefficient type. Scalar copies read only valid
  /// values at the original window offsets, including unaligned/narrow windows.
  bool NormalizeCoefficients(const CallPtr& call, std::vector<StmtPtr>& stmts, std::vector<ExprPtr>& args,
                             bool tensor) {
    // In asymmetric mode both descriptors must match, so normalize the entire
    // coefficient group when even one operand is a metadata view.
    bool needs_copy = false;
    for (size_t i = 1; i < args.size(); ++i) {
      auto operand = AsVarLike(call->args_[i]);
      if (!operand || !AsVarLike(args[i])) return false;
      needs_copy |= windows_.count(operand.get()) || coefficient_views_.count(operand.get());
      if (IsOp(call, "tile.dequant")) {
        // TDEQUANT broadcasts column zero. Keep CPU simulation and device row reads identical.
        const auto cols = As<ConstInt>(GetValidShape(As<TileType>(args[i]->GetType()))[1]);
        needs_copy |= !cols || cols->value_ != 1;
      }
      if (tensor) {
        const auto coefficient = As<TileType>(args[i]->GetType());
        const auto view = tile_view_semantics::GetEffectiveTileView(*coefficient);
        const auto rows = As<ConstInt>(coefficient->shape_[0]);
        needs_copy |= !tile_view_semantics::ShapeExprListsEquivalent(
                          coefficient->shape_, As<TileType>(args[1]->GetType())->shape_) ||
                      !rows || rows->value_ % 8 != 0 || TileLayoutSpec::From(view) != TileLayoutSpec::DN() ||
                      view.pad != PadValue::null || view.compact != CompactMode::null;
      }
    }
    if (!needs_copy) return false;

    const auto& span = call->span_;
    const auto coeff = As<TileType>(args[1]->GetType());
    const auto rows = As<ConstInt>(coeff->shape_[0]);
    INTERNAL_CHECK_SPAN(rows, span) << call->op_->name_ << " coefficient rows must be static";
    constexpr int64_t kFp32Block = 8;
    const auto padded_rows = (rows->value_ + kFp32Block - 1) / kFp32Block * kFp32Block;
    const auto one = std::make_shared<ConstInt>(1, DataType::INDEX, span);
    const auto padded = std::make_shared<ConstInt>(padded_rows, DataType::INDEX, span);
    const auto shape = std::make_shared<MakeTuple>(std::vector<ExprPtr>{padded, one}, span);

    for (size_t i = 1; i < args.size(); ++i) {
      args[i] = CopyCoefficient(AsVarLike(call->args_[i]), AsVarLike(args[i]), shape, stmts, span);
    }
    return true;
  }

  /// Preserve loop initializer shape and valid extent so loop/yield types
  /// remain unchanged. An unaligned column-vector slice cannot use the A5
  /// Vec TEXTRACT instruction (which requires ND); a scalar copy is legal.
  /// Remap the IterArg, not the initializer, because the original initializer
  /// may still be independently used by the body.
  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    std::vector<StmtPtr> copies;
    for (const auto& carry : op->iter_args_) {
      if (!coefficient_chain_.count(carry.get())) continue;
      const auto initial = AsVarLike(carry->initValue_);
      if (!initial || (!windows_.count(initial.get()) && !coefficient_views_.count(initial.get()))) {
        continue;
      }
      const auto type = As<TileType>(initial->GetType());
      const auto valid = GetValidShape(type);
      const auto valid_cols = As<ConstInt>(valid[1]);
      const auto rows = As<ConstInt>(type->shape_[0]);
      const auto cols = As<ConstInt>(type->shape_[1]);
      const auto view = tile_view_semantics::GetEffectiveTileView(*type);
      // This copy preserves the original physical descriptor. Larger
      // multi-column carries are handled by ordinary slice materialization.
      if (!valid_cols || valid_cols->value_ != 1 || !rows || !cols ||
          (cols->value_ == 1 ? rows->value_ % 8 != 0 || view.blayout != TileLayout::col_major
                             : cols->value_ % 8 != 0 || view.blayout != TileLayout::row_major)) {
        continue;
      }
      auto shape = std::make_shared<MakeTuple>(type->shape_, op->span_);
      auto materialized = CopyCoefficient(initial, AsVarLike(VisitExpr(initial)), shape, copies, op->span_,
                                          type->memory_space_.has_value());
      var_remap_[carry.get()] =
          std::make_shared<IterArg>(carry->name_hint_, materialized->GetType(), materialized, carry->span_);
    }
    auto loop = IRMutator::VisitLoopStmt_(op);
    if (copies.empty()) return loop;
    copies.push_back(loop);
    return SeqStmts::Flatten(std::move(copies), op->span_);
  }

  VarPtr CopyCoefficient(const VarPtr& original, const VarPtr& operand, const ExprPtr& shape,
                         std::vector<StmtPtr>& stmts, const Span& span, bool force_vec = true) {
    const auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
    const auto window = windows_.find(original.get());
    ExprPtr base = operand;
    ExprPtr row_offset = zero;
    ExprPtr col_offset = zero;
    bool transposed = false;
    if (window != windows_.end()) {
      base = VisitExpr(window->second.base);
      row_offset = VisitExpr(window->second.off_row);
      col_offset = VisitExpr(window->second.off_col);
      transposed = window->second.transposed;
    }
    return CopyCoefficientColumn(operand, base, row_offset, col_offset, transposed, shape, stmts, span,
                                 force_vec);
  }

  const std::unordered_map<const Var*, VarPtr>* column_copies_;
  const std::unordered_map<const Var*, SliceInfo>& windows_;
  const std::unordered_set<const Var*>& coefficient_views_;
  const std::unordered_set<const Var*> coefficient_chain_;
};

/// Phase 2 — rewrite canonicalizable `tile.slice` consumers: Mat slices are
/// folded into `tile.extract` / matmul, hazardous col-expand operands get fresh
/// storage, and unaligned Vec operands are materialized before ordinary ops.
class CanonicalizeMutator : public IRMutator {
 public:
  CanonicalizeMutator(const SliceCollector& collector, const SliceStorageAnalysis& storage)
      : slices_(collector.slices),
        non_canonical_slices_(collector.non_canonical_slices),
        plain_slice_aliases_(collector.plain_slice_aliases),
        view_slice_aliases_(collector.view_slice_aliases),
        storage_(storage),
        reindexed_views_(collector.reindexed_views),
        windows_(collector.windows),
        packed_windows_(collector.packed_windows),
        scalar_defs_(collector.scalar_defs) {}

  /// FixPipe writes to caller-owned storage. Check the original slice and any
  /// aliases that can feed it before planning extracts or rewriting yields.
  void CheckPeerWritebackDestinations(const SliceStorageAnalysis& storage,
                                      const std::unordered_map<const Var*, SliceInfo>& windows) const {
    std::unordered_set<const Var*> visited;
    for (const auto& call : storage.PeerWritebacks()) {
      const auto dst = AsVarLike(call->args_[1]);
      if (!dst) continue;
      std::vector<const Var*> pending{dst.get()};
      while (!pending.empty()) {
        const auto* var = pending.back();
        pending.pop_back();
        if (!visited.insert(var).second) continue;
        const auto window = windows.find(var);
        if (window != windows.end()) {
          CHECK_SPAN(!NeedsAlignedVecMaterialization(window->second), call->span_)
              << "Single-lane tpush_to_aiv requires a statically 32-byte aligned mailbox slice";
        }
        if (const auto* sources = storage.FindAliasSources(var)) {
          pending.insert(pending.end(), sources->begin(), sources->end());
        }
      }
    }
  }

  /// Phase 2a — choose the Vec slices to materialize at their DEFINITION.
  ///
  /// A consumer-site `tile.extract` lands wherever the consumer is, which is not
  /// necessarily where the author put the slice: a slice written inside one
  /// `pl.split_aiv` region and consumed inside the next moves into the
  /// consumer's region, changing which region owns the read.  Replacing the
  /// definition instead keeps the extract in the author's region, and a slice
  /// with several consumers is copied once rather than once per consumer.
  ///
  /// A slice qualifies when some consumer would materialize it (the same
  /// predicates the consumer-site rewrites apply) and nothing in the function
  /// writes its storage (see `SliceStorageAnalysis`).  A slice whose storage
  /// may be written keeps the consumer-site placement — only there does the
  /// copy read what the view would have read.
  ///
  /// `slice_order` is program order, so a chained slice is planned after its
  /// source and is rebased onto the source's extract when that was planned.
  void PlanDefinitionSiteExtracts(const std::vector<VarPtr>& slice_order,
                                  const SliceStorageAnalysis& storage) {
    std::unordered_set<const Var*> rebased_slices;
    for (const auto& slice_var : slice_order) {
      // Packed decoders read byte carriers at the consumer. Direct NZ casts
      // need the original descriptor for their native alignment check.
      if (packed_windows_.count(slice_var.get())) continue;
      if (auto ait = plain_slice_aliases_.find(slice_var.get()); ait != plain_slice_aliases_.end()) {
        const Var* src = ait->second.source.get();
        if (auto planned = definition_site_extracts_.find(src); planned != definition_site_extracts_.end()) {
          planned_aliases_.emplace(slice_var.get(), planned->second.result_var);
          plain_slice_aliases_.erase(ait);
        } else if (auto pait = planned_aliases_.find(src); pait != planned_aliases_.end()) {
          planned_aliases_.emplace(slice_var.get(), pait->second);
          plain_slice_aliases_.erase(ait);
        } else if (rebased_slices.count(src)) {
          if (auto sit = slices_.find(src); sit != slices_.end()) {
            ait->second.info = sit->second;
            rebased_slices.insert(slice_var.get());
          } else if (auto ncit = non_canonical_slices_.find(src); ncit != non_canonical_slices_.end()) {
            ait->second.info = ncit->second;
            rebased_slices.insert(slice_var.get());
          } else if (auto sait = plain_slice_aliases_.find(src); sait != plain_slice_aliases_.end()) {
            ait->second.info = sait->second.info;
            rebased_slices.insert(slice_var.get());
          }
        }
        continue;
      }
      if (auto vit = view_slice_aliases_.find(slice_var.get()); vit != view_slice_aliases_.end()) {
        const Var* src = vit->second.source.get();
        if (definition_site_extracts_.count(src) || planned_aliases_.count(src) ||
            planned_views_.count(src)) {
          planned_views_.insert(slice_var.get());
          view_slice_aliases_.erase(vit);
        } else if (rebased_slices.count(src)) {
          if (auto sit = slices_.find(src); sit != slices_.end()) {
            vit->second.info = sit->second;
            rebased_slices.insert(slice_var.get());
          } else if (auto ncit = non_canonical_slices_.find(src); ncit != non_canonical_slices_.end()) {
            vit->second.info = ncit->second;
            rebased_slices.insert(slice_var.get());
          } else if (auto sait = plain_slice_aliases_.find(src); sait != plain_slice_aliases_.end()) {
            vit->second.info = sait->second.info;
            rebased_slices.insert(slice_var.get());
          } else if (auto svit = view_slice_aliases_.find(src); svit != view_slice_aliases_.end()) {
            vit->second.info = svit->second.info;
            rebased_slices.insert(slice_var.get());
          }
        }
        continue;
      }
      if (auto ncit = non_canonical_slices_.find(slice_var.get()); ncit != non_canonical_slices_.end()) {
        if (RebaseOnPlannedSource(ncit->second, slice_var->span_, rebased_slices,
                                  /*allow_non_canonical_source=*/true)) {
          rebased_slices.insert(slice_var.get());
        }
        const auto* uses = storage.FindUses(slice_var.get());
        if (!uses || !IsVecOrUnassigned(ncit->second)) continue;
        // A 4-arg (or chained) Vec slice consumed by `col_expand_*` always
        // materializes into a fresh copy + `tile.set_validshape` so
        // `memory_planner=PTOAS` does not merge away its narrowed valid_shape
        // and MemRef-less / parameter-backed sources do not emit an undefined
        // lazy-materialization target.
        const bool materializes =
            uses->col_expand || (uses->vec_operand && NeedsAlignedVecMaterialization(ncit->second));
        if (!materializes || storage.MayBeWritten(slice_var.get())) continue;
        std::vector<StmtPtr> stmts;
        auto result_var = AppendMaterializedValue(
            slice_var, TrackedSliceRef{&ncit->second, slice_var, /*is_non_canonical=*/true, false},
            slice_var->span_, stmts);
        definition_site_extracts_.emplace(slice_var.get(),
                                          PlannedMaterialization{std::move(stmts), std::move(result_var)});
        continue;
      }
      auto& info = slices_.at(slice_var.get());
      if (RebaseOnPlannedSource(info, slice_var->span_, rebased_slices,
                                /*allow_non_canonical_source=*/false)) {
        rebased_slices.insert(slice_var.get());
      }
      const auto* uses = storage.FindUses(slice_var.get());
      if (!uses || !IsVecOrUnassigned(info)) continue;
      const bool needs_col_expand_mat =
          MaterializationCorruptsSource(slice_var, info) || NeedsColExpandUnsupportedTextract(slice_var);
      const bool materializes = (uses->col_expand && needs_col_expand_mat) ||
                                (uses->vec_operand && NeedsAlignedVecMaterialization(info));
      if (!materializes || storage.MayBeWritten(slice_var.get())) continue;
      std::vector<StmtPtr> stmts;
      auto result_var = AppendMaterializedValue(
          slice_var, TrackedSliceRef{&info, slice_var, /*is_non_canonical=*/false, false}, slice_var->span_,
          stmts);
      definition_site_extracts_.emplace(slice_var.get(),
                                        PlannedMaterialization{std::move(stmts), std::move(result_var)});
    }
  }

 protected:
  ExprPtr VisitExpr_(const CallPtr& op) override {
    auto result = IRMutator::VisitExpr_(op);
    const auto call = As<Call>(result);
    if (!IsOp(call, "tile.extract") || (call->args_.size() != 4 && call->args_.size() != 5)) return result;
    const auto src = AsVarLike(call->args_[0]);
    const auto it = slices_.find(src.get());
    const auto src_tile = As<TileType>(call->args_[0]->GetType());
    const auto dst_tile = As<TileType>(call->GetType());
    if (src && src_tile && dst_tile && dst_tile->memory_space_ == MemorySpace::Mat &&
        (call->args_.size() == 5 || call->HasKwarg("pre_quant") || call->GetKwarg<bool>("pre_relu", false) ||
         src_tile->dtype_ != dst_tile->dtype_)) {
      const auto* base = it == slices_.end() ? src.get() : it->second.base.get();
      CHECK_SPAN(HasExactAccumulatorOrigin(base), call->span_)
          << "tile.extract FIXPIPE requires an exact accumulator window; pass the original accumulator and "
             "absolute offsets when using a narrowed, reshaped or carried view";
    }
    if (it == slices_.end()) return result;
    // TEXTRACT and its packed scale both index the original accumulator.
    // Rebuild with absolute coordinates while retaining all instruction operands.
    const auto& info = it->second;
    auto args = call->args_;
    args[0] = VisitExpr(info.base);
    args[1] = MakeCanonicalIndexAdd(args[1], VisitExpr(info.off_row), call->span_);
    args[2] = MakeCanonicalIndexAdd(args[2], VisitExpr(info.off_col), call->span_);
    return OpRegistry::GetInstance().Create("tile.extract", args, call->kwargs_, call->span_);
  }

  StmtPtr VisitStmt_(const AssignStmtPtr& op) override {
    if (op && op->var_) {
      auto planned = definition_site_extracts_.find(op->var_.get());
      if (planned != definition_site_extracts_.end()) {
        // Re-visit RHS operands so any enclosing remapped IterArg or planned
        // slice is substituted while preserving each planned result Var's identity.
        std::vector<StmtPtr> emitted;
        emitted.reserve(planned->second.stmts.size());
        for (const auto& stmt : planned->second.stmts) {
          if (auto assign = As<AssignStmt>(stmt)) {
            auto new_val = VisitExpr(assign->value_);
            if (new_val.get() != assign->value_.get()) {
              auto copy = MutableCopy(assign);
              copy->value_ = std::move(new_val);
              emitted.push_back(std::move(copy));
            } else {
              emitted.push_back(stmt);
            }
          } else {
            emitted.push_back(VisitStmt(stmt));
          }
        }
        // Every later reference to the slice now reads the extract. SSA puts
        // the definition before its uses, so the remap is in place in time.
        var_remap_[op->var_.get()] = planned->second.result_var;
        return SeqStmts::Flatten(std::move(emitted), op->span_);
      }
    }
    auto base = IRMutator::VisitStmt_(op);
    auto assign = As<AssignStmt>(base);
    if (!assign) return base;
    // Packed views are metadata only. The cast reads their carriers at its use site.
    if (packed_windows_.count(assign->var_.get())) return base;
    auto call = As<Call>(assign->value_);
    if (call && IsOp(call, "tile.cast") && !call->args_.empty()) {
      const auto source = AsVarLike(call->args_[0]);
      const auto it = packed_windows_.find(source.get());
      if (it != packed_windows_.end()) {
        if (call->GetKwarg<TensorLayout>("layout", TensorLayout::ND) == TensorLayout::NZ) return base;
        if (call->GetKwarg<DataType>("target_type") == DataType::BF16 &&
            NeedsAlignedVecMaterialization(it->second)) {
          return MaterializePackedCast(assign, call, source, it->second);
        }
      }
    }
    if (auto rewrite = TryRewriteMatmul(assign)) return SeqStmts::Flatten(std::move(*rewrite), assign->span_);
    if (auto rewrite = TryRewriteColExpand(assign)) {
      return SeqStmts::Flatten(std::move(*rewrite), assign->span_);
    }
    if (auto rewrite = TryMaterializeUnalignedVecCall(call)) {
      auto new_assign = MutableCopy(assign);
      new_assign->value_ = rewrite->call;
      rewrite->extracts.push_back(new_assign);
      return SeqStmts::Flatten(std::move(rewrite->extracts), assign->span_);
    }
    if (auto rewrite = TryMaterializeUnalignedVecAlias(assign)) return *rewrite;
    return base;
  }

  StmtPtr VisitStmt_(const EvalStmtPtr& op) override {
    auto base = IRMutator::VisitStmt_(op);
    auto eval = As<EvalStmt>(base);
    if (!eval) return base;
    auto call = As<Call>(eval->expr_);
    auto rewrite = TryMaterializeUnalignedVecCall(call);
    if (!rewrite) return base;

    auto new_eval = MutableCopy(eval);
    new_eval->expr_ = rewrite->call;
    rewrite->extracts.push_back(new_eval);
    return SeqStmts::Flatten(std::move(rewrite->extracts), eval->span_);
  }

  ControlFlowBodyPtr VisitControlFlowBody(const ControlFlowBodyPtr& op) override {
    auto yield = IRMutator::VisitControlFlowBody(op);
    std::vector<StmtPtr> extracts;
    std::vector<ExprPtr> new_values = yield->yield_values_;
    for (size_t i = 0; i < yield->yield_values_.size(); ++i) {
      auto value = AsVarLike(yield->yield_values_[i]);
      auto ref = FindTrackedVecSlice(value);
      if (!ref || !NeedsAlignedVecMaterialization(*ref->info)) continue;
      new_values[i] = AppendMaterializedValue(value, *ref, yield->span_, extracts);
    }
    if (extracts.empty()) return yield;

    // A deferred Vec copy feeding a yield still belongs to the trailing split region.
    return transform_utils::AppendInTrailingScope(yield->WithYieldValues(std::move(new_values)), extracts);
  }

 private:
  struct MaterializedCall {
    std::vector<StmtPtr> extracts;
    CallPtr call;
  };

  /// Operand layout of the matmul family: (lhs index, rhs index) or nullopt.
  static std::optional<std::pair<size_t, size_t>> MatmulOperandIndices(const CallPtr& call) {
    if (!call || !call->op_) return std::nullopt;
    if (IsOp(call, "tile.matmul") || IsOp(call, "tile.matmul_bias")) {
      return call->args_.size() >= 2 ? std::optional<std::pair<size_t, size_t>>({0, 1}) : std::nullopt;
    }
    if (IsOp(call, "tile.matmul_acc")) {
      return call->args_.size() >= 3 ? std::optional<std::pair<size_t, size_t>>({1, 2}) : std::nullopt;
    }
    return std::nullopt;
  }

  /// Build `var = tile.extract(base, off_row, off_col, slice_shape,
  /// target_memory=target)` for a slice operand that needs materialization. The
  /// slice's result tile shape is forwarded as the extract shape — passing the
  /// existing shape expressions through (rather than extracting int64 values
  /// and rebuilding ConstInts) keeps the path safe under future symbolic dims.
  AssignStmtPtr BuildOperandExtract(const VarPtr& slice_var, const SliceInfo& info, MemorySpace target,
                                    const Span& span) {
    auto slice_tile = As<TileType>(slice_var->GetType());
    INTERNAL_CHECK(slice_tile && slice_tile->shape_.size() == 2)
        << "CanonicalizeTileSlice: materialized slice must have a 2-D TileType result";
    auto shape_tuple = NormalizeStaticShapeTuple(slice_tile->shape_, span);
    std::vector<ExprPtr> args = {VisitExpr(info.base), VisitExpr(info.off_row), VisitExpr(info.off_col),
                                 shape_tuple};
    std::vector<std::pair<std::string, std::any>> kwargs = {{"target_memory", target}};
    auto& reg = OpRegistry::GetInstance();
    auto call = reg.Create("tile.extract", args, kwargs, span);
    auto var = std::make_shared<Var>(slice_var->name_hint_ + "_textract", call->GetType(), span);
    return std::make_shared<AssignStmt>(var, call, span);
  }

  // A5 can extract signed byte carriers at any column. Use the full parent's
  // pitch for each row and decode from a fresh, aligned window-sized tile.
  StmtPtr MaterializePackedCast(const AssignStmtPtr& assign, const CallPtr& cast, const VarPtr& window,
                                const SliceInfo& info) {
    const auto tile = As<TileType>(window->GetType());
    const auto valid = GetValidShape(tile);
    if (tile_view_semantics::HasZeroValidExtent(valid)) return assign;
    const auto& span = cast->span_;
    const auto columns = As<ConstInt>(tile->shape_[1]);
    CHECK_SPAN(!columns || columns->value_ % kVecOperandAlignmentBytes == 0, span)
        << "Decoding an unaligned FP4 slice requires a physical row width divisible by "
        << kVecOperandAlignmentBytes
        << " carrier bytes. Pad the slice's physical width and use valid_shape for the valid carriers.";
    auto& registry = OpRegistry::GetInstance();
    std::vector<StmtPtr> stmts;
    auto bind = [&](const std::string& suffix, const CallPtr& value) {
      auto var = std::make_shared<Var>(assign->var_->name_hint_ + suffix, value->GetType(), span);
      stmts.push_back(std::make_shared<AssignStmt>(var, value, span));
      return var;
    };
    const auto bytes = bind("_carriers", registry.Create("tile.reinterpret_view", {VisitExpr(info.base)},
                                                         {{"dtype", DataType::INT8}}, span));
    const auto shape = std::make_shared<MakeTuple>(tile->shape_, span);
    auto copy =
        bind("_window",
             registry.Create("tile.extract", {bytes, VisitExpr(info.off_row), VisitExpr(info.off_col), shape},
                             {{"target_memory", MemorySpace::Vec}}, span));
    if (!tile_view_semantics::ShapeExprListsEquivalent(valid, GetValidShape(As<TileType>(copy->GetType())))) {
      copy = bind("_valid", registry.Create("tile.set_validshape",
                                            {copy, VisitExpr(valid[0]), VisitExpr(valid[1])}, {}, span));
    }
    auto args = cast->args_;
    args[0] =
        bind("_packed", registry.Create("tile.reinterpret_view", {copy}, {{"dtype", tile->dtype_}}, span));
    stmts.push_back(std::make_shared<AssignStmt>(
        assign->var_, registry.Create("tile.cast", args, cast->kwargs_, span), span));
    return SeqStmts::Flatten(std::move(stmts), span);
  }

  /// If `assign` is a matmul-family op with a Mat-slice lhs/rhs operand, return
  /// the per-operand `tile.extract` statement(s) followed by the rebuilt
  /// matmul.  Returns nullopt when no operand is a Mat slice.
  std::optional<std::vector<StmtPtr>> TryRewriteMatmul(const AssignStmtPtr& assign) {
    auto call = As<Call>(assign->value_);
    if (!call) return std::nullopt;
    auto indices = MatmulOperandIndices(call);
    if (!indices) return std::nullopt;

    const Span& sp = call->span_;
    std::vector<StmtPtr> extracts;
    std::vector<ExprPtr> new_args = call->args_;
    bool rewrote = false;

    auto rewrite_operand = [&](size_t arg_idx, MemorySpace target) {
      auto operand = AsVarLike(call->args_[arg_idx]);
      if (!operand) return;
      auto it = slices_.find(operand.get());
      if (it == slices_.end() || !it->second.is_mat) return;
      auto extract = BuildOperandExtract(operand, it->second, target, sp);
      extracts.push_back(extract);
      new_args[arg_idx] = extract->var_;
      rewrote = true;
    };
    rewrite_operand(indices->first, MemorySpace::Left);
    rewrite_operand(indices->second, MemorySpace::Right);
    if (!rewrote) return std::nullopt;

    auto& reg = OpRegistry::GetInstance();
    auto new_call = reg.Create(call->op_->name_, new_args, call->kwargs_, sp);
    auto new_assign = MutableCopy(assign);
    new_assign->value_ = new_call;
    std::vector<StmtPtr> out = std::move(extracts);
    out.push_back(new_assign);
    return out;
  }

  /// True when a slice offset is dynamic (either component is not a `ConstInt`).
  /// A dynamic offset cannot be encoded as a `ConstInt` address, so the slice
  /// buffer falls back to the bare source base and the lazy `pto.textract`
  /// materialization writes the extracted window into the source's row 0
  /// (#1640).  A const offset is folded into `base + off` by
  /// `AllocateMemoryAddr`, so the destination address is at least correct — but
  /// see `IsContiguousWindow` for why that alone is not enough.
  static bool IsDynamicSliceOffset(const SliceInfo& info) {
    return !As<ConstInt>(info.off_row) || !As<ConstInt>(info.off_col);
  }

  /// True when the slice's window occupies one unbroken run of bytes in the base
  /// tile's buffer — i.e. it is a single row, or it spans every column of the
  /// base.  Only such a window has a row pitch equal to the *dense* pitch of the
  /// slice's own (source-inherited) buffer, which is what makes the lazy
  /// `pto.textract` materialization an identity copy.
  ///
  /// A column slice of a multi-row tile is NOT contiguous: `pto.textract` has to
  /// repack strided (base cols) -> dense (slice cols), and its destination —
  /// `base + off`, inside the still-live source — overlaps its own input.  Row 0
  /// happens to land on its source address, every later row is written over data
  /// the extract has not read yet, and the source is destroyed (#2010).  Returns
  /// false conservatively when the shapes are not 2-D `ConstInt` (rewriting is
  /// always safe; skipping the rewrite is not).
  static bool IsContiguousWindow(const VarPtr& slice_var, const SliceInfo& info) {
    auto slice_tile = As<TileType>(slice_var->GetType());
    auto base_tile = info.base ? As<TileType>(info.base->GetType()) : nullptr;
    if (!slice_tile || !base_tile) return false;
    if (slice_tile->shape_.size() != 2 || base_tile->shape_.size() != 2) return false;
    auto slice_rows = As<ConstInt>(slice_tile->shape_[0]);
    auto slice_cols = As<ConstInt>(slice_tile->shape_[1]);
    auto base_cols = As<ConstInt>(base_tile->shape_[1]);
    if (!slice_rows || !slice_cols || !base_cols) return false;
    return slice_rows->value_ == 1 || slice_cols->value_ == base_cols->value_;
  }

  /// True when codegen's lazy `pto.textract` materialization of this slice into
  /// its own source-inherited buffer would NOT be an identity copy — i.e. it
  /// would corrupt the source.  Either the destination address is wrong (dynamic
  /// offset, #1640) or the destination layout is wrong (non-contiguous window,
  /// #2010).  Such a slice must be materialized through a `tile.extract` into a
  /// fresh, non-aliasing buffer instead.
  static bool MaterializationCorruptsSource(const VarPtr& slice_var, const SliceInfo& info) {
    return IsDynamicSliceOffset(info) || !IsContiguousWindow(slice_var, info);
  }

  struct TrackedSliceRef {
    const SliceInfo* info = nullptr;
    VarPtr slice_var;
    bool is_non_canonical = false;
    bool is_view_alias = false;
  };

  struct PlannedMaterialization {
    std::vector<StmtPtr> stmts;
    VarPtr result_var;
  };

  std::optional<TrackedSliceRef> FindTrackedVecSlice(const VarPtr& operand) const {
    if (!operand) return std::nullopt;
    if (auto it = slices_.find(operand.get()); it != slices_.end()) {
      return TrackedSliceRef{&it->second, operand, /*is_non_canonical=*/false, /*is_view_alias=*/false};
    }
    if (auto ncit = non_canonical_slices_.find(operand.get()); ncit != non_canonical_slices_.end()) {
      return TrackedSliceRef{&ncit->second, operand, /*is_non_canonical=*/true, /*is_view_alias=*/false};
    }
    if (auto ait = plain_slice_aliases_.find(operand.get()); ait != plain_slice_aliases_.end()) {
      return TrackedSliceRef{&ait->second.info, ait->second.slice_var, ait->second.is_non_canonical,
                             /*is_view_alias=*/false};
    }
    if (auto vit = view_slice_aliases_.find(operand.get()); vit != view_slice_aliases_.end()) {
      return TrackedSliceRef{&vit->second.info, vit->second.slice_var, vit->second.is_non_canonical,
                             /*is_view_alias=*/true};
    }
    return std::nullopt;
  }

  /// True when codegen's lazy `pto.textract` materialization for a Vec slice
  /// feeding `tile.col_expand_*` is unsupported on the active target (e.g.
  /// `INT16`/`INT32` on A2/A3, where `pto.textract` accepts only
  /// `i8`/`f16`/`bf16`/`f32`).
  static bool NeedsColExpandUnsupportedTextract(const VarPtr& slice_var) {
    auto slice_tile = slice_var ? As<TileType>(slice_var->GetType()) : nullptr;
    return slice_tile && !SupportsVecTextract(slice_tile->dtype_);
  }

  /// Append `tile.set_validshape` on `copy_var` whenever `operand` carries a
  /// narrower `valid_shape` than `copy_var`. `copy_var` must be a fresh
  /// allocated tile (never a `tile.reinterpret_view` / tile view), so the
  /// narrowing remains legal under `memory_planner=PTOAS`.
  VarPtr AppendSetValidShapeIfNeeded(const VarPtr& copy_var, const VarPtr& operand, const Span& sp,
                                     std::vector<StmtPtr>& stmts) {
    if (auto op_tile = As<TileType>(operand->GetType())) {
      const auto valid = GetValidShape(op_tile);
      const auto ext_valid = GetValidShape(As<TileType>(copy_var->GetType()));
      if (valid.size() == 2 && !tile_view_semantics::ShapeExprListsEquivalent(valid, ext_valid)) {
        auto to_index_extent = [&](const ExprPtr& extent) -> ExprPtr {
          auto visited = VisitExpr(extent);
          auto scalar_type = As<ScalarType>(visited->GetType());
          if (scalar_type && scalar_type->dtype_.IsIndexLike()) return visited;
          if (auto c = As<ConstInt>(visited)) {
            return std::make_shared<ConstInt>(c->value_, DataType::INDEX, visited->span_);
          }
          auto cast_expr = MakeCast(visited, DataType::INDEX, sp);
          auto cast_var = std::make_shared<Var>(operand->name_hint_ + "_valid_idx", cast_expr->GetType(), sp);
          stmts.push_back(std::make_shared<AssignStmt>(cast_var, cast_expr, sp));
          return cast_var;
        };
        auto& reg = OpRegistry::GetInstance();
        auto narrow_call = reg.Create(
            "tile.set_validshape", {copy_var, to_index_extent(valid[0]), to_index_extent(valid[1])}, {}, sp);
        auto narrow_var = std::make_shared<Var>(operand->name_hint_ + "_valid", narrow_call->GetType(), sp);
        stmts.push_back(std::make_shared<AssignStmt>(narrow_var, narrow_call, sp));
        return narrow_var;
      }
    }
    return copy_var;
  }

  /// Emit a fresh non-aliasing Vec copy for `operand`, selecting an arch- and
  /// dtype-supported copy op and preserving any narrower `valid_shape`:
  /// - `tile.extract` + optional `tile.set_validshape` when Vec `pto.textract`
  ///   supports the dtype (all floats/i8 on A2/A3, all dtypes on A5);
  /// - `tile.adds(base, 0)` + optional `tile.set_validshape` for aligned
  ///   full-tile `[0, 0]` `INT16`/`INT32` windows on A2/A3 (identical offset
  ///   and stride, safe even when `tile.adds` is inplace-safe);
  /// - equal-width `tile.reinterpret_view` + `.not_inplace_safe()` `tile.extract`
  ///   + optional `tile.set_validshape` + reverse `tile.reinterpret_view` for
  ///   shifted, dynamic-offset, non-contiguous, or unaligned non-textract Vec
  ///   slices on A2/A3 (narrowing BEFORE the reverse view keeps PTOAS planner
  ///   legal).
  VarPtr AppendMaterializedOperand(const VarPtr& operand, const SliceInfo& info, const Span& sp,
                                   std::vector<StmtPtr>& stmts) {
    auto slice_tile = As<TileType>(operand->GetType());
    INTERNAL_CHECK(slice_tile && slice_tile->shape_.size() == 2)
        << "CanonicalizeTileSlice: materialized slice must have a 2-D TileType result";
    if (SupportsVecTextract(slice_tile->dtype_)) {
      auto extract = BuildOperandExtract(operand, info, MemorySpace::Vec, sp);
      stmts.push_back(extract);
      return AppendSetValidShapeIfNeeded(extract->var_, operand, sp, stmts);
    }

    auto& reg = OpRegistry::GetInstance();
    auto base_expr = VisitExpr(info.base);
    auto base_tile = As<TileType>(info.base->GetType());
    const bool full_identity_window =
        IsConstValue(info.off_row, 0) && IsConstValue(info.off_col, 0) && base_tile &&
        tile_view_semantics::ShapeExprListsEquivalent(base_tile->shape_, slice_tile->shape_);
    // A2/A3 TEXTRACT rejects INT16/INT32. For a full-tile `[0, 0]` aligned
    // INT16/INT32 window, `tile.adds(base, 0)` has identical offset and row
    // stride and copies into a fresh Vec allocation without lossy conversion.
    // Non-identity windows (shifted, dynamic-offset, non-contiguous, or
    // unaligned) must not use inplace-safe `tile.adds` because MemoryReuse may
    // alias dst onto base (#2010); route them through `.not_inplace_safe()`
    // equal-width carrier `tile.extract` below.
    if (full_identity_window && !NeedsAlignedVecMaterialization(info) &&
        (slice_tile->dtype_ == DataType::INT16 || slice_tile->dtype_ == DataType::INT32)) {
      auto zero = std::make_shared<ConstInt>(0, slice_tile->dtype_, sp);
      auto copy_call = reg.Create("tile.adds", {base_expr, zero}, sp);
      auto copy_var = std::make_shared<Var>(operand->name_hint_ + "_copy", copy_call->GetType(), sp);
      stmts.push_back(std::make_shared<AssignStmt>(copy_var, copy_call, sp));
      return AppendSetValidShapeIfNeeded(copy_var, operand, sp, stmts);
    }

    // Non-identity or unaligned non-textract Vec slice on A2/A3: reinterpret
    // through an equal-width carrier dtype accepted by A2/A3 `pto.textract`,
    // extract into a fresh non-aliasing Vec tile, apply `tile.set_validshape`
    // on the fresh extract BEFORE the reverse `tile.reinterpret_view`, and
    // reinterpret back to the slice's dtype.
    if (auto carrier = VecTextractCarrierDType(slice_tile->dtype_);
        carrier.has_value() && base_tile &&
        !tile_view_semantics::GetEffectiveTileLayout(*base_tile).IsBoxed()) {
      auto bind = [&](const std::string& suffix, const CallPtr& call) {
        auto var = std::make_shared<Var>(operand->name_hint_ + suffix, call->GetType(), sp);
        stmts.push_back(std::make_shared<AssignStmt>(var, call, sp));
        return var;
      };
      auto src_carrier =
          bind("_carrier", reg.Create("tile.reinterpret_view", {base_expr}, {{"dtype", *carrier}}, sp));
      auto shape_tuple = NormalizeStaticShapeTuple(slice_tile->shape_, sp);
      VarPtr extracted =
          bind("_textract",
               reg.Create("tile.extract",
                          {src_carrier, VisitExpr(info.off_row), VisitExpr(info.off_col), shape_tuple},
                          {{"target_memory", MemorySpace::Vec}}, sp));
      extracted = AppendSetValidShapeIfNeeded(extracted, operand, sp, stmts);
      return bind("_reinterp",
                  reg.Create("tile.reinterpret_view", {extracted}, {{"dtype", slice_tile->dtype_}}, sp));
    }

    auto extract = BuildOperandExtract(operand, info, MemorySpace::Vec, sp);
    stmts.push_back(extract);
    return AppendSetValidShapeIfNeeded(extract->var_, operand, sp, stmts);
  }

  /// Materialize a tracked slice or buffer-aliasing view chain rooted at a
  /// tracked slice. For a view alias (`tile.reshape`, `tile.reinterpret_view`,
  /// `tile.transpose_view`, `tile.set_validshape`), materialize the underlying
  /// slice first and replay the view op(s) on top of the fresh buffer so writes
  /// through the original view remain aliased to the root storage.
  VarPtr AppendMaterializedValue(const VarPtr& operand, const TrackedSliceRef& ref, const Span& sp,
                                 std::vector<StmtPtr>& stmts) {
    if (!ref.is_view_alias) {
      if (ref.info->base && view_slice_aliases_.count(ref.info->base.get())) {
        auto base_ref = FindTrackedVecSlice(ref.info->base);
        if (base_ref) {
          auto mat_base = AppendMaterializedValue(ref.info->base, *base_ref, sp, stmts);
          SliceInfo rebased = *ref.info;
          rebased.base = mat_base;
          return AppendMaterializedOperand(operand, rebased, sp, stmts);
        }
      }
      return AppendMaterializedOperand(operand, *ref.info, sp, stmts);
    }

    std::vector<std::pair<VarPtr, CallPtr>> chain;
    VarPtr cur = operand;
    while (cur) {
      auto vit = view_slice_aliases_.find(cur.get());
      if (vit == view_slice_aliases_.end()) break;
      if (vit->second.view_call) chain.emplace_back(cur, vit->second.view_call);
      cur = vit->second.source;
    }
    auto root_ref = FindTrackedVecSlice(cur);
    INTERNAL_CHECK(root_ref && !root_ref->is_view_alias)
        << "CanonicalizeTileSlice: view alias chain must terminate at a tracked slice";
    VarPtr materialized = AppendMaterializedValue(cur, *root_ref, sp, stmts);
    auto& reg = OpRegistry::GetInstance();
    for (auto it = chain.rbegin(); it != chain.rend(); ++it) {
      const auto& [view_var, view_call] = *it;
      std::vector<ExprPtr> new_args;
      new_args.reserve(view_call->args_.size());
      new_args.push_back(materialized);
      for (size_t i = 1; i < view_call->args_.size(); ++i) {
        new_args.push_back(VisitExpr(view_call->args_[i]));
      }
      auto replayed = reg.Create(view_call->op_->name_, new_args, view_call->kwargs_, sp);
      auto replayed_var = std::make_shared<Var>(view_var->name_hint_ + "_mat", replayed->GetType(), sp);
      stmts.push_back(std::make_shared<AssignStmt>(replayed_var, replayed, sp));
      materialized = replayed_var;
    }
    return materialized;
  }

  /// If `assign` is a col-expand op with a Vec `tile.slice` operand whose lazy
  /// materialization would corrupt its source, return a fresh
  /// `tile.extract(src, off_row, off_col, shape, target_memory=Vec)` for each
  /// such operand followed by the rebuilt col-expand op (issues #1640, #2010).
  ///
  /// Codegen materializes a subview operand of the `pto.tcolexpand*` family via
  /// `pto.textract` into the slice's own result buffer (pto_ops_shared.cpp).
  /// That buffer inherits — and aliases — the source's allocation, so the
  /// extract writes into its own still-live input.  This is harmless only when
  /// the write is an identity copy: the destination address must be right (const
  /// offset) *and* its dense layout must match the source window's (a contiguous
  /// window).  Otherwise the repack destroys the source — see
  /// `MaterializationCorruptsSource`.  Materializing through `tile.extract`
  /// (which gets its own fresh non-inherited allocation) removes the aliasing.
  /// Identity-copy slices are left untouched so they keep sharing the source
  /// buffer rather than paying for a duplicate allocation.
  /// Returns nullopt when no operand is such a Vec slice.
  std::optional<std::vector<StmtPtr>> TryRewriteColExpand(const AssignStmtPtr& assign) {
    auto call = As<Call>(assign->value_);
    if (!call || !call->op_ || !IsColExpandMaterializingOp(call->op_) || call->args_.size() != 2) {
      return std::nullopt;
    }

    const Span& sp = call->span_;
    std::vector<StmtPtr> extracts;
    std::vector<ExprPtr> new_args = call->args_;
    bool rewrote = false;

    // Both operands are materialized by the codegen lazy path, so both can be
    // a hazardous Vec slice.
    for (size_t i = 0; i < call->args_.size(); ++i) {
      auto operand = AsVarLike(call->args_[i]);
      auto ref = FindTrackedVecSlice(operand);
      if (!ref) continue;
      // Only Vec-or-unassigned slices: an explicit non-Vec slice (Left/Right/Acc)
      // feeding a col-expand op keeps the later InferTileMemorySpace implicit
      // move(..., Vec) path; rewriting it here would synthesize a tile.extract
      // from the wrong source memory class.  (memory_space is unset before that
      // pass — treat nullopt as Vec.)
      const auto& ms = ref->info->memory_space;
      if (ms.has_value() && *ms != MemorySpace::Vec) continue;
      // Always materialize non-canonical (4-arg / narrowed) Vec slices for
      // col-expand: leaving them for lazy codegen materialization drops their
      // narrowing under `memory_planner=PTOAS` and emits an undefined SSA
      // target for MemRef-less / parameter-backed sources.
      if (!ref->is_non_canonical && !MaterializationCorruptsSource(ref->slice_var, *ref->info) &&
          !NeedsAlignedVecMaterialization(*ref->info) && !NeedsColExpandUnsupportedTextract(ref->slice_var)) {
        continue;  // identity textract, safe
      }
      new_args[i] = AppendMaterializedValue(operand, *ref, sp, extracts);
      rewrote = true;
    }
    if (!rewrote) return std::nullopt;

    auto& reg = OpRegistry::GetInstance();
    auto new_call = reg.Create(call->op_->name_, new_args, call->kwargs_, sp);
    auto new_assign = MutableCopy(assign);
    new_assign->value_ = new_call;
    std::vector<StmtPtr> out = std::move(extracts);
    out.push_back(new_assign);
    return out;
  }

  static constexpr int64_t kVecOperandAlignmentBytes = 32;
  static constexpr int64_t kBitsPerByte = 8;
  static constexpr int64_t kVecOperandAlignmentBits = kVecOperandAlignmentBytes * kBitsPerByte;

  /// Normalize an integer into [0, modulus), including negative offsets.
  static int64_t PositiveModulo(int64_t value, int64_t modulus) {
    int64_t result = value % modulus;
    return result < 0 ? result + modulus : result;
  }

  /// Return the slice base-address offset modulo the 32-byte Vec operand
  /// alignment, in bits, when it can be proved statically.  The root tile's
  /// allocation is aligned; the slice adds
  /// `(row * base_cols + col) * storage_bits`.
  ///
  /// Dynamic offsets remain safe when their scalar SSA expressions have a
  /// known multiple that makes the corresponding row/column bit offset a
  /// multiple of the alignment. Calculating entirely modulo 256 avoids
  /// overflow for large static shapes and also handles packed sub-byte dtypes
  /// correctly.
  std::optional<int64_t> VecSliceAddressModulo(const SliceInfo& info) const {
    auto base_tile = info.base ? As<TileType>(info.base->GetType()) : nullptr;
    if (!base_tile || base_tile->shape_.size() != 2) return std::nullopt;

    const int64_t storage_bits = static_cast<int64_t>(storage_size::GetStorageBitWidth(base_tile->dtype_));
    if (storage_bits <= 0) return std::nullopt;

    // Root allocations use the -1 planning sentinel and are aligned. Preserve
    // a concrete MemRef byte offset when one is already known; a symbolic base
    // offset makes the inherited address unprovable.
    int64_t base_bits = 0;
    if (base_tile->memref_.has_value()) {
      auto byte_offset = As<ConstInt>((*base_tile->memref_)->byte_offset_);
      if (!byte_offset) return std::nullopt;
      if (byte_offset->value_ >= 0) {
        base_bits = PositiveModulo(byte_offset->value_, kVecOperandAlignmentBytes) * kBitsPerByte;
      }
    }

    auto col = As<ConstInt>(info.off_col);
    int64_t col_bits = 0;
    if (col) {
      col_bits =
          PositiveModulo(col->value_, kVecOperandAlignmentBits) * storage_bits % kVecOperandAlignmentBits;
    } else {
      std::unordered_set<const Var*> visiting;
      const int64_t col_multiple = KnownMultipleModuloAlignment(info.off_col, scalar_defs_, visiting);
      if (col_multiple * storage_bits % kVecOperandAlignmentBits != 0) return std::nullopt;
    }

    auto row = As<ConstInt>(info.off_row);
    if (row && row->value_ == 0) return (base_bits + col_bits) % kVecOperandAlignmentBits;

    auto base_cols = As<ConstInt>(base_tile->shape_[1]);
    if (!base_cols) return std::nullopt;
    const int64_t row_stride_bits =
        PositiveModulo(base_cols->value_, kVecOperandAlignmentBits) * storage_bits % kVecOperandAlignmentBits;
    if (!row) {
      std::unordered_set<const Var*> visiting;
      const int64_t row_multiple = KnownMultipleModuloAlignment(info.off_row, scalar_defs_, visiting);
      return row_multiple * row_stride_bits % kVecOperandAlignmentBits == 0
                 ? std::optional<int64_t>((base_bits + col_bits) % kVecOperandAlignmentBits)
                 : std::nullopt;
    }

    const int64_t row_bits =
        PositiveModulo(row->value_, kVecOperandAlignmentBits) * row_stride_bits % kVecOperandAlignmentBits;
    return (base_bits + row_bits + col_bits) % kVecOperandAlignmentBits;
  }

  /// True when the slice is explicitly Vec-resident or still awaits the
  /// default Vec assignment from InferTileMemorySpace.
  static bool IsVecOrUnassigned(const SliceInfo& info) {
    return !info.memory_space.has_value() || *info.memory_space == MemorySpace::Vec;
  }

  /// True unless the Vec slice's inherited base address can be proved 32-byte
  /// aligned.  Unknown shape/offset cases are materialized conservatively.
  bool NeedsAlignedVecMaterialization(const SliceInfo& info) const {
    if (!IsVecOrUnassigned(info)) return false;
    if (info.base) {
      if (auto vit = view_slice_aliases_.find(info.base.get()); vit != view_slice_aliases_.end()) {
        if (NeedsAlignedVecMaterialization(vit->second.info)) return true;
      }
    }
    auto address_modulo = VecSliceAddressModulo(info);
    return !address_modulo.has_value() || *address_modulo != 0;
  }

  /// Materialize every unaligned Vec slice operand of an ordinary call through
  /// a fresh Vec copy.  This is deliberately consumer-independent:
  /// the alignment contract belongs to PTO vector operands, not to one
  /// elementwise opcode. `tile.slice` is only another view and remains peeled;
  /// pure buffer-aliasing views (`tile.reshape`, `tile.reinterpret_view`,
  /// `tile.transpose_view`, `tile.set_validshape`) keep aliasing and propagate
  /// slice provenance to actual read consumers; `tile.extract` has its own
  /// direct slice-folding rewrite above.
  std::optional<MaterializedCall> TryMaterializeUnalignedVecCall(const CallPtr& call) {
    if (!call || !call->op_ || IsOp(call, "tile.slice") || IsOp(call, "tile.extract") ||
        IsPureBufferAliasingViewCall(call)) {
      return std::nullopt;
    }

    const Span& sp = call->span_;
    std::vector<StmtPtr> extracts;
    std::vector<ExprPtr> new_args = call->args_;
    bool rewrote = false;
    for (size_t i = 0; i < call->args_.size(); ++i) {
      // Never redirect a caller-observable write destination (e.g. `tile.write`,
      // `tile.fillpad_inplace`, `tile.assemble`) into a detached copy.
      if (CallWritesObservableOperand(call, i)) continue;
      auto operand = AsVarLike(call->args_[i]);
      auto ref = FindTrackedVecSlice(operand);
      if (!ref || !NeedsAlignedVecMaterialization(*ref->info)) continue;
      new_args[i] = AppendMaterializedValue(operand, *ref, sp, extracts);
      rewrote = true;
    }
    if (!rewrote) return std::nullopt;

    auto& reg = OpRegistry::GetInstance();
    auto new_call = reg.Create(call->op_->name_, new_args, call->kwargs_, sp);
    return MaterializedCall{std::move(extracts), std::move(new_call)};
  }

  /// Handle a plain SSA alias (`a = source`) of a tracked Vec slice.
  /// When the slice is unaligned and its storage is never written, materialize
  /// directly at the alias assignment so the slice cannot escape via SSA
  /// identity. When storage may be written (or the slice is aligned), keep the
  /// zero-copy alias (Phase 1 already recorded `a` in `plain_slice_aliases_`
  /// or `view_slice_aliases_` so reads materialize against current storage
  /// while writes hit the root).
  std::optional<StmtPtr> TryMaterializeUnalignedVecAlias(const AssignStmtPtr& assign) {
    auto source = AsVarLike(assign->value_);
    if (!source) return std::nullopt;
    auto ref = FindTrackedVecSlice(source);
    if (!ref) return std::nullopt;
    if (!NeedsAlignedVecMaterialization(*ref->info) || storage_.MayBeWritten(source.get())) {
      return std::nullopt;
    }
    auto source_tile = As<TileType>(source->GetType());
    if (!ref->is_non_canonical && !ref->is_view_alias && source_tile &&
        SupportsVecTextract(source_tile->dtype_) &&
        (!ref->info->base || !view_slice_aliases_.count(ref->info->base.get()))) {
      auto extract = BuildOperandExtract(source, *ref->info, MemorySpace::Vec, assign->span_);
      auto new_assign = MutableCopy(assign);
      new_assign->value_ = extract->value_;
      return new_assign;
    }
    std::vector<StmtPtr> stmts;
    auto materialized = AppendMaterializedValue(source, *ref, assign->span_, stmts);
    auto new_assign = MutableCopy(assign);
    new_assign->value_ = materialized;
    stmts.push_back(new_assign);
    return SeqStmts::Flatten(std::move(stmts), assign->span_);
  }

  /// Materialize unaligned slice initializers before a loop and replace the
  /// corresponding `IterArg` with the fresh aligned buffer. Remap the `IterArg`
  /// (never the initializer Var itself) so direct references to the slice
  /// inside the loop body still materialize against current storage.
  StmtPtr VisitLoopStmt_(const LoopStmtPtr& op) override {
    std::vector<StmtPtr> extracts;
    std::vector<const Expr*> remapped_iter_args;
    for (const auto& iter_arg : op->iter_args_) {
      auto init = AsVarLike(VisitExpr(iter_arg->initValue_));
      auto ref = FindTrackedVecSlice(init);
      if (!ref || !NeedsAlignedVecMaterialization(*ref->info)) continue;
      auto materialized = AppendMaterializedValue(init, *ref, op->span_, extracts);
      var_remap_[iter_arg.get()] = std::make_shared<IterArg>(iter_arg->name_hint_, materialized->GetType(),
                                                             materialized, iter_arg->span_);
      remapped_iter_args.push_back(iter_arg.get());
    }

    auto new_loop = IRMutator::VisitLoopStmt_(op);
    for (const auto* iter_arg : remapped_iter_args) var_remap_.erase(iter_arg);
    if (extracts.empty()) return new_loop;
    extracts.push_back(new_loop);
    return SeqStmts::Flatten(std::move(extracts), op->span_);
  }

  /// Re-derive a chained slice's peeled window when its source's own window
  /// changed: planned sources become the new base (the extract is a fresh,
  /// dense buffer, so the chained offset restarts from it), and a source that
  /// was itself rebased propagates its new base and offsets.
  bool RebaseOnPlannedSource(SliceInfo& info, const Span& span,
                             const std::unordered_set<const Var*>& rebased_slices,
                             bool allow_non_canonical_source) {
    auto planned = definition_site_extracts_.find(info.source.get());
    if (planned != definition_site_extracts_.end()) {
      info.base = planned->second.result_var;
      info.off_row = info.source_off_row;
      info.off_col = info.source_off_col;
      return true;
    }
    if (auto pait = planned_aliases_.find(info.source.get()); pait != planned_aliases_.end()) {
      info.base = pait->second;
      info.off_row = info.source_off_row;
      info.off_col = info.source_off_col;
      return true;
    }
    if (!rebased_slices.count(info.source.get())) return false;
    if (auto source = slices_.find(info.source.get()); source != slices_.end()) {
      info.base = source->second.base;
      info.off_row = MakeCanonicalIndexAdd(source->second.off_row, info.source_off_row, span);
      info.off_col = MakeCanonicalIndexAdd(source->second.off_col, info.source_off_col, span);
      return true;
    }
    if (auto ait = plain_slice_aliases_.find(info.source.get()); ait != plain_slice_aliases_.end()) {
      if (allow_non_canonical_source || !ait->second.is_non_canonical) {
        info.base = ait->second.info.base;
        info.off_row = MakeCanonicalIndexAdd(ait->second.info.off_row, info.source_off_row, span);
        info.off_col = MakeCanonicalIndexAdd(ait->second.info.off_col, info.source_off_col, span);
        return true;
      }
    }
    if (!allow_non_canonical_source) return false;
    if (auto nc_source = non_canonical_slices_.find(info.source.get());
        nc_source != non_canonical_slices_.end()) {
      info.base = nc_source->second.base;
      info.off_row = MakeCanonicalIndexAdd(nc_source->second.off_row, info.source_off_row, span);
      info.off_col = MakeCanonicalIndexAdd(nc_source->second.off_col, info.source_off_col, span);
      return true;
    }
    return false;
  }

  // The canonical offsets may be complete for their immediate base while an earlier reshape or
  // control-flow edge hides another window. Follow every possible storage source of that base.
  bool HasExactAccumulatorOrigin(const Var* base) const {
    std::vector<const Var*> pending{base};
    std::unordered_set<const Var*> visited;
    while (!pending.empty()) {
      const auto* var = pending.back();
      pending.pop_back();
      if (!visited.insert(var).second) continue;
      if (windows_.count(var) || reindexed_views_.count(var)) return false;
      if (const auto* sources = storage_.FindAliasSources(var)) {
        pending.insert(pending.end(), sources->begin(), sources->end());
      }
    }
    return true;
  }

  /// Own copy: planning rebases chained windows in place.
  std::unordered_map<const Var*, SliceInfo> slices_;
  std::unordered_map<const Var*, SliceInfo> non_canonical_slices_;
  std::unordered_map<const Var*, SliceCollector::PlainSliceAliasInfo> plain_slice_aliases_;
  std::unordered_map<const Var*, SliceCollector::ViewSliceAliasInfo> view_slice_aliases_;
  /// Plain SSA aliases whose underlying slice was replaced by a definition-site
  /// extract; maps alias Var -> the planned extract/set_validshape result Var.
  std::unordered_map<const Var*, VarPtr> planned_aliases_;
  /// Buffer-aliasing views whose underlying slice was replaced by a
  /// definition-site materialization (so the view itself now reads an aligned
  /// fresh buffer once `IRMutator` remaps its input).
  std::unordered_set<const Var*> planned_views_;
  const SliceStorageAnalysis& storage_;
  const std::unordered_set<const Var*>& reindexed_views_;
  const std::unordered_map<const Var*, SliceInfo>& windows_;
  const std::unordered_map<const Var*, SliceInfo>& packed_windows_;
  const std::unordered_map<const Var*, ExprPtr>& scalar_defs_;
  /// Slice Var -> the `tile.extract` (+ optional `tile.set_validshape`) that
  /// replaces its definition.
  std::unordered_map<const Var*, PlannedMaterialization> definition_site_extracts_;
};

/// Phase 3a — collect uses outside removable slices. A slice keeps its
/// source live only if the slice itself is live.
class VarUseCollector : public IRVisitor {
 public:
  explicit VarUseCollector(const SliceCollector& collector,
                           const std::unordered_set<const Var*>* coefficient_views)
      : collector_(collector), coefficient_views_(coefficient_views) {}
  std::unordered_set<const Var*> used;
  std::unordered_map<const Var*, const Var*> slice_sources;

 protected:
  void VisitStmt_(const AssignStmtPtr& op) override {
    const auto var = op->var_.get();
    const bool coefficient_view = coefficient_views_ && coefficient_views_->count(var);
    const bool removable = coefficient_views_
                               ? coefficient_view
                               : collector_.slices.count(var) || collector_.non_canonical_slices.count(var) ||
                                     collector_.plain_slice_aliases.count(var) ||
                                     collector_.view_slice_aliases.count(var) ||
                                     collector_.packed_windows.count(var);
    if (removable) {
      if (const auto source = AsVarLike(op->value_)) {
        slice_sources.emplace(var, source.get());
        return;
      }
      const auto call = As<Call>(op->value_);
      if (call && !call->args_.empty() &&
          (IsOp(call, "tile.slice") || IsOp(call, "tile.set_validshape") ||
           IsPureBufferAliasingViewCall(call) || coefficient_view)) {
        const auto source = AsVarLike(call->args_[0]);
        if (!source) {
          VisitExpr(op->value_);
          return;
        }
        slice_sources.emplace(var, source.get());
        for (size_t i = 1; i < call->args_.size(); ++i) VisitExpr(call->args_[i]);
        return;
      }
    }
    VisitExpr(op->value_);
  }
  void VisitVarLike_(const VarPtr& op) override {
    used.insert(op.get());
    IRVisitor::VisitVarLike_(op);
  }

 private:
  const SliceCollector& collector_;
  const std::unordered_set<const Var*>* coefficient_views_;
};

/// Phase 3b — drop the AssignStmts whose result Var is in the `dead` set.
class DropDeadSliceMutator : public IRMutator {
 public:
  explicit DropDeadSliceMutator(const std::unordered_set<const Var*>& dead) : dead_(dead) {}

 protected:
  StmtPtr VisitStmt_(const SeqStmtsPtr& op) override {
    std::vector<StmtPtr> out;
    out.reserve(op->stmts_.size());
    bool changed = false;
    for (const auto& child : op->stmts_) {
      auto assign = As<AssignStmt>(child);
      if (assign && assign->var_ && dead_.count(assign->var_.get())) {
        changed = true;  // dead Mat-slice definition — drop it
        continue;
      }
      auto visited = VisitStmt(child);
      if (visited.get() != child.get()) changed = true;
      out.push_back(visited);
    }
    if (!changed) return op;
    return SeqStmts::Flatten(std::move(out), op->span_);
  }

 private:
  const std::unordered_set<const Var*>& dead_;
};

/// Propagate liveness back through pure views in reverse definition order.
StmtPtr DropDeadViews(const StmtPtr& body, const SliceCollector& collector,
                      const std::unordered_set<const Var*>* coefficient_views = nullptr,
                      const std::vector<ExprPtr>& returned_values = {}) {
  VarUseCollector uses(collector, coefficient_views);
  uses.VisitStmt(body);
  for (const auto& value : returned_values) uses.VisitExpr(value);
  std::unordered_set<const Var*> dead;
  const auto& order = coefficient_views ? collector.removable_view_order : collector.slice_order;
  for (auto it = order.rbegin(); it != order.rend(); ++it) {
    const auto* var = it->get();
    const auto source = uses.slice_sources.find(var);
    if (source == uses.slice_sources.end()) continue;
    if (uses.used.count(var)) {
      uses.used.insert(source->second);
    } else {
      dead.insert(var);
    }
  }
  return dead.empty() ? body : DropDeadSliceMutator(dead).VisitStmt(body);
}

}  // namespace

ConversionResult MaterializeTensorCoefficientLoad(ConversionResult lowered) {
  auto load = As<Call>(lowered.result);
  if (IsOp(load, "tile.reshape") && lowered.prologue.size() == 1) {
    const auto binding = As<AssignStmt>(lowered.prologue[0]);
    if (binding && binding->var_ == load->args_[0]) load = As<Call>(binding->value_);
  }
  if (!IsOp(load, "tile.load")) return lowered;
  const auto source = AsTensorTypeLike(load->args_[0]->GetType());
  const auto tile = As<TileType>(lowered.result->GetType());
  const auto window = As<MakeTuple>(load->args_[2]);
  if (!source || !tile || !window || source->shape_.size() < 2 ||
      !IsConstValue(window->elements_.back(), 1)) {
    return lowered;
  }
  const auto layout = source->tensor_view_ ? source->tensor_view_->layout : TensorLayout::ND;
  if (layout != TensorLayout::ND || IsConstValue(source->shape_.back(), 1)) return lowered;
  const auto& span = load->span_;
  const auto shape = tile_conversion_utils::MakeShapeTuple(tile->shape_, span);
  auto args = load->args_;
  // An ND TLOAD retains GM pitch, including the stride between batches of a
  // rank-reduced slice. Only its valid column is transferred.
  const auto pitch = std::make_shared<ConstInt>(8, DataType::INDEX, span);
  auto wide = window->elements_;
  wide.back() = pitch;
  args[2] = tile_conversion_utils::MakeShapeTuple(wide, span);
  auto& registry = OpRegistry::GetInstance();
  auto transfer = registry.Create("tile.load", args, load->kwargs_, span);
  auto base = std::make_shared<Var>("coefficient_window", transfer->GetType(), span);
  std::vector<StmtPtr> stmts{std::make_shared<AssignStmt>(base, transfer, span)};
  if (wide.size() > 2) {
    // Dropped axes are singleton, so row-packing the local transfer keeps the
    // selected row at [row, 0] and the original GM offsets stay on the TLOAD.
    const auto local_shape = tile_conversion_utils::MakeShapeTuple({tile->shape_[0], pitch}, span);
    const auto reshape = registry.Create("tile.reshape", {base, local_shape}, span);
    base = std::make_shared<Var>("coefficient_rows", reshape->GetType(), span);
    stmts.push_back(std::make_shared<AssignStmt>(base, reshape, span));
  }
  const auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
  auto packed = CopyCoefficientColumn(base, base, zero, zero, false, shape, stmts, span, true);
  return ConversionResult{std::move(stmts), packed};
}

StmtPtr LowerTensorRowQuantCoefficients(const StmtPtr& body, std::vector<ExprPtr>& returned_values,
                                        const std::unordered_map<const Var*, VarPtr>& column_copies) {
  SliceCollector collector;
  collector.VisitStmt(body);
  for (const auto& [target, source] : column_copies) collector.AddCoefficientRoot(source);
  RowWiseCoefficientMutator mutator(collector, &column_copies);
  auto normalized = mutator.VisitStmt(body);
  normalized = mutator.PrepareReturns(normalized, returned_values);
  auto views = collector.CoefficientViewChain();
  return DropDeadViews(normalized, collector, &views, returned_values);
}

Pass CanonicalizeTileSlice() {
  auto pass_func = [](const FunctionPtr& func) -> FunctionPtr {
    if (!func || !func->body_) return func;
    if (!IsInCoreType(func->func_type_)) return func;

    // Phase 1 — index every canonical tile.slice.
    auto collector = std::make_unique<SliceCollector>();
    auto new_body = func->body_;
    collector->VisitStmt(new_body);

    // Row-wise quantization and dequantization can read the original coefficient storage directly,
    // even when a transpose or other intermediate view is not independently
    // representable by PTOAS. Drop its dead pure views before the generic
    // slice materializer could try to allocate or lower them.
    if (collector->HasCoefficientOperands()) {
      auto normalized = RowWiseCoefficientMutator(*collector).VisitStmt(new_body);
      if (normalized.get() != new_body.get()) {
        auto coefficient_views = collector->CoefficientViewChain();
        new_body = DropDeadViews(normalized, *collector, &coefficient_views);
        collector = std::make_unique<SliceCollector>();
        collector->VisitStmt(new_body);
      }
    }

    // Phase 2 — materialize Vec slices at their definition where that is
    // provably equivalent, then fold or materialize the remaining consumers.
    if (!collector->windows.empty() || !collector->reindexed_views.empty()) {
      SliceStorageAnalysis storage;
      storage.VisitStmt(new_body);
      storage.PropagatePlainAliasUses(collector->plain_alias_order);
      CanonicalizeMutator mutator(*collector, storage);
      mutator.CheckPeerWritebackDestinations(storage, collector->windows);
      mutator.PlanDefinitionSiteExtracts(collector->slice_order, storage);
      new_body = mutator.VisitStmt(new_body);
      new_body = DropDeadViews(new_body, *collector);
    }

    if (new_body.get() == func->body_.get()) return func;
    auto new_func = MutableCopy(func);
    new_func->body_ = new_body;
    return new_func;
  };
  return CreateFunctionPass(pass_func, kPassName, kCanonicalizeTileSliceProperties);
}

}  // namespace pass
}  // namespace ir
}  // namespace pypto
