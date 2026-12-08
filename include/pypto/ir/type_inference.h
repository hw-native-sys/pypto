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
 * @file type_inference.h
 * @brief Type inference utilities for operator type deduction
 *
 * This file provides utilities for automatic type deduction in operator
 * registration, including broadcasting shape inference, data type promotion,
 * and type compatibility checking.
 */

#ifndef PYPTO_IR_TYPE_INFERENCE_H_
#define PYPTO_IR_TYPE_INFERENCE_H_

#include <any>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/tile_view_semantics.h"
#include "pypto/ir/transforms/printer.h"  // NOLINT(misc-include-cleaner) -- needed for operator<< on ExprPtr
#include "pypto/ir/type.h"

namespace pypto {
namespace ir {

/**
 * @brief Result of shape broadcasting
 *
 * Contains the broadcast result shape or an error message if broadcasting fails.
 */
struct BroadcastResult {
  bool success;                // Whether broadcasting succeeded
  std::vector<ExprPtr> shape;  // Resulting broadcast shape (empty if failed)
  std::string error_message;   // Error message if broadcasting failed

  /**
   * @brief Create a successful broadcast result
   */
  static BroadcastResult Success(std::vector<ExprPtr> result_shape) {
    return BroadcastResult{true, std::move(result_shape), ""};
  }

  /**
   * @brief Create a failed broadcast result with error message
   */
  static BroadcastResult Failure(std::string message) {
    return BroadcastResult{false, {}, std::move(message)};
  }
};

/**
 * @brief Broadcast two shapes following NumPy-style broadcasting rules
 *
 * Broadcasting rules:
 * - Dimensions are aligned from right to left
 * - Size 1 dimensions are broadcast to match the other operand
 * - Missing dimensions are treated as size 1
 * - If dimensions don't match and neither is 1, broadcasting fails
 *
 * Examples:
 * - [4, 8] + [4, 8] -> [4, 8]
 * - [4, 8] + [8] -> [4, 8]
 * - [4, 1] + [8] -> [4, 8]
 * - [4, 8] + [5] -> Error (8 != 5)
 *
 * @param shape1 First shape
 * @param shape2 Second shape
 * @return BroadcastResult with the resulting shape or error
 */
BroadcastResult BroadcastShapes(const std::vector<ExprPtr>& shape1, const std::vector<ExprPtr>& shape2);

/**
 * @brief Promote two data types to a common type
 *
 * Type promotion rules follow standard numeric promotion:
 * - If types are the same, return that type
 * - Float types take precedence over integer types
 * - Larger types take precedence over smaller types
 * - Signed types take precedence over unsigned types of the same size
 *
 * Examples:
 * - INT32 + INT32 -> INT32
 * - INT32 + FP32 -> FP32
 * - INT32 + INT64 -> INT64
 * - UINT32 + INT32 -> INT32
 *
 * @param dtype1 First data type
 * @param dtype2 Second data type
 * @return Promoted data type, or std::nullopt if types are incompatible
 */
std::optional<DataType> PromoteDataTypes(DataType dtype1, DataType dtype2);

/**
 * @brief Check if two types are compatible for binary operations
 *
 * Types are compatible if:
 * - Both are scalar types
 * - Both are tensor types (shapes may differ for broadcasting)
 * - Both are tile types (shapes may differ for broadcasting)
 *
 * @param type1 First type
 * @param type2 Second type
 * @return true if types are compatible
 */
bool CheckTypeCompatibility(const TypePtr& type1, const TypePtr& type2);

/**
 * @brief Extract data type from a type pointer
 *
 * Works for ScalarType, TensorType, and TileType.
 *
 * @param type Type pointer
 * @return Data type, or std::nullopt if type is not a scalar/tensor/tile type
 */
std::optional<DataType> ExtractDataType(const TypePtr& type);

/**
 * @brief Extract shape from a tensor or tile type
 *
 * @param type Type pointer
 * @return Shape vector, or empty vector if type is not a tensor/tile type
 */
std::vector<ExprPtr> ExtractShape(const TypePtr& type);

/**
 * @brief Check if a dimension expression represents a constant value
 *
 * @param dim Dimension expression
 * @return std::optional with the constant value, or std::nullopt if not constant
 */
std::optional<int64_t> GetConstantDimension(const ExprPtr& dim);

/**
 * @brief Check if two dimension expressions are equal
 *
 * Handles both constant and symbolic dimensions.
 * For constant dimensions, compares values.
 * For symbolic dimensions, applies expression simplification and proves
 * equality via the arithmetic analyzer (e.g. (x + 64) - x and
 * (x + 128) - (x + 64) are both recognised as 64).
 *
 * @param dim1 First dimension
 * @param dim2 Second dimension
 * @return true if dimensions are equal
 */
bool DimensionsEqual(const ExprPtr& dim1, const ExprPtr& dim2);

/**
 * @brief Tri-state result for symbolic valid-extent proof obligations
 *
 * A relation is true or false only when the arithmetic analyzer can prove that
 * result. Symbolic relations that cannot be decided remain unknown.
 */
enum class ProofResult {
  kTrue,
  kFalse,
  kUnknown,
};

/**
 * @brief Prove whether two valid-extent expressions are equal
 *
 * Recognizes structural identity, equal constants, and relations established
 * by the arithmetic analyzer.
 */
ProofResult ProveValidExtentEqual(const ExprPtr& lhs, const ExprPtr& rhs);

/**
 * @brief Enforce what a Cube <-> Vector boundary can carry in its valid_shape.
 *
 * The FIFO slot is written by the producer at its PHYSICAL column pitch and read
 * back by each lane with pto-isa's own geometry, which it derives from the
 * POPPED tile's runtime valid extents (``popVecTileFromGMFiFo``):
 * ``gmStrideR = validCol`` (doubled for the left-right codes) and
 * ``subAIVOffset = subBlockId * validRow * validCol`` (``* validCol`` for
 * left-right). Both only reconstruct the producer's rectangle when the COLUMN
 * extent is the full physical box, which is why a narrowed column extent has no
 * carrier across this boundary at all -- on LEFT_RIGHT it is additionally the
 * split axis, so it would have to be per-lane, which nothing can express.
 *
 * Called from the boundary op's own deduction (``tile.aiv_shard`` /
 * ``tile.aic_gather``) AND from the transport code choice
 * (``split_axis::ShardSplitCode``), so a hand-written
 * ``tile.tpush_to_aiv`` / ``tile.tpop_from_aic`` pair is held to the same
 * contract as a compiler-generated boundary.
 *
 * @param op_name Op name for diagnostics.
 * @param shape The tile's PHYSICAL shape (rank 2; other ranks return).
 * @param valid The tile's valid_shape.
 * @param split_axis 0 (UP_DOWN), 1 (LEFT_RIGHT), or -1 for a split=0 crossing.
 * @param halve Whether this boundary actually splits (a gather passes false).
 * @param span Span for diagnostics.
 * @throws pypto::ValueError naming the shapes that would work.
 */
void CheckSplitBoundaryCarriesValid(const std::string& op_name, const std::vector<ExprPtr>& shape,
                                    const std::vector<ExprPtr>& valid, int split_axis, bool halve,
                                    const Span& span);

/**
 * @brief Prove whether one valid-extent expression is less than or equal to another
 *
 * @return kTrue when lhs <= rhs is proven, kFalse when lhs > rhs is proven,
 *         and kUnknown otherwise
 */
ProofResult ProveValidExtentLessEqual(const ExprPtr& lhs, const ExprPtr& rhs);

/**
 * @brief Kinds of malformed explicit valid shapes
 */
enum class ValidShapeBoundsViolation {
  kRankMismatch,
  kNegativeExtent,
  kExceedsPhysicalExtent,
};

/**
 * @brief A structured valid-shape validation failure
 */
struct ValidShapeBoundsError {
  ValidShapeBoundsViolation violation;
  std::optional<size_t> dimension;
  std::string message;
};

/**
 * @brief Validate the standing bounds invariant for an explicit valid shape
 *
 * Checks rank(valid) == rank(physical) and every provable violation of
 * 0 <= valid[i] <= physical[i]. Unknown symbolic relations are accepted.
 * An empty valid shape represents the full physical shape and is valid.
 *
 * @param valid Explicit valid shape, or empty for implicit full validity
 * @param physical Physical shape
 * @param type_kind Shaped type name used in diagnostics
 * @return All provable violations
 */
std::vector<ValidShapeBoundsError> ValidateValidShapeBounds(const std::vector<ExprPtr>& valid,
                                                            const std::vector<ExprPtr>& physical,
                                                            const std::string& type_kind);

/**
 * @brief Validate the operand contract of ``tile.gather_row`` / ``tensor.gather_row``
 *
 * Shared by the two deducers (tile and tensor level) so the contract is stated
 * once and the user hits it at trace time rather than in a pass or the backend.
 * Enforces, for ``args = (dst, src, dst_offset, src_offset, shapes[, valid_shape])``:
 *
 * - every ``shapes`` element is a ``ConstInt`` — it sizes ``pto.subview``, whose
 *   ``sizes`` ptoas types as a static ``I64ArrayAttr``, so a dynamic window is
 *   not expressible at all;
 * - ``valid_shape``, when present, matches ``shapes`` in rank and violates
 *   ``0 <= valid_shape[i] <= shapes[i]`` in no *provable* way — a symbolic extent
 *   that cannot be decided is accepted, since that dynamic case is the whole
 *   point of the operand;
 * - ``valid_shape`` is fully static when ``transpose=True``, because that path
 *   lowers through a DN2NZ ``pto.tload`` that would need a runtime column extent
 *   on a boxed NZ tile.
 *
 * Note the bounds check cannot be left to ``TypeChecker``'s
 * ``ValidateValidShapeBounds`` sweep: gather_row's ``valid_shape`` narrows only
 * the transfer and never reaches the result ``TileType``/``TensorType``, so the
 * verifier has nothing to inspect.
 *
 * @param args Operand list, 5 or 6 entries
 * @param kwargs Operator kwargs, read for ``transpose``
 * @param op_name Operator name used in diagnostics
 */
void CheckGatherRowOperands(const std::vector<ExprPtr>& args,
                            const std::vector<std::pair<std::string, std::any>>& kwargs,
                            const std::string& op_name);

/// Native DMA requires a unit physical inner stride. With transpose=True,
/// gather_row presents the source's last axis as the inner axis of a DN view.
void ValidateDmaInnerStride(const TensorTypePtr& tensor, const Span& span, const std::string& op_name,
                            bool transpose = false);

/**
 * @brief Validate the optional ``init_cond`` operand of an accumulating matmul
 *
 * ``matmul_acc(acc, lhs, rhs, init_cond)`` overwrites ``acc`` with ``lhs @ rhs``
 * on the steps where ``init_cond`` holds and accumulates into it otherwise. The
 * predicate is an ordinary SSA value rather than a kwarg because it may be
 * loop-dependent (the split-K ``k == 0`` idiom); registry kwargs only carry
 * compile-time constants.
 *
 * @param args Operand list; the operand at @p index is validated when present
 * @param index Position of ``init_cond``. Nothing is checked when the operand
 *              list is shorter, since the predicate is optional.
 * @param op_name Operator name used in diagnostics
 */
void CheckMatmulInitCond(const std::vector<ExprPtr>& args, size_t index, const std::string& op_name);

/**
 * @brief Data type the Cube accumulator holds for a matmul over these operands
 *
 * The L0C accumulator is fixed by the operand domain, not by anything the caller
 * asks for. Pairs the hardware really multiplies are listed in
 * ``backend::kCubeOperandPairs`` and answer from there (every matmul pair
 * accumulates in FP32 except INT8 x INT8, which accumulates in INT32); any other
 * pair falls back to the historical rule, two floats accumulate in FP32 and
 * everything else in INT32. ``tile.matmul`` and the ``tensor.matmul`` that lowers
 * to it must agree on this, so both read it here.
 *
 * @param lhs Left operand element type
 * @param rhs Right operand element type
 * @return The L0C element type for this operand pair
 */
DataType MatmulAccumulatorDataType(DataType lhs, DataType rhs);

/**
 * @brief Validate a matmul operand pair and return its accumulator dtype
 *
 * Accepts a pair when it is a known-good Cube matmul pair (``backend::
 * kCubeOperandPairs``, which on A5 includes the mixed FP8 orders E4M3FN x E5M2
 * and E5M2 x E4M3FN) **or** when both operands share one dtype. The second arm
 * preserves the historical "identical lhs and rhs" contract: dtypes PTOAS would
 * reject anyway still reach it as they always have, and only the backend's own
 * check rejects them. Per-architecture availability is not decided here — the
 * same DSL program is legal or not depending on the compilation target, which
 * type deduction does not see; the matmul codegen checks it against the
 * configured backend instead.
 *
 * @param lhs Left operand element type
 * @param rhs Right operand element type
 * @param op_name Operator name used in diagnostics
 * @return The L0C element type the product accumulates in
 */
DataType ValidateMatmulOperandDataTypes(DataType lhs, DataType rhs, const std::string& op_name);

/// Validate opt-in HF32 rounding: two rank-2 FP32 operands and a supported mode.
void CheckMatmulTf32Mode(const std::vector<std::pair<std::string, std::any>>& kwargs, DataType lhs,
                         DataType rhs, size_t lhs_rank, size_t rhs_rank, const Span& span,
                         const std::string& op_name);

/**
 * @brief Can the Cube writeback turn @p accumulator into @p out without a scale?
 *
 * The matmul result leaves L0C through the FIXPIPE, and the plain (no quant
 * parameter) writeback offers exactly one conversion: the float narrowing
 * ``f32 -> f16`` / ``f32 -> bf16`` (``QuantMode_t::F322F16`` / ``F322BF16``; see
 * ``GetCastPreQuantMode`` in pto-isa ``npu/a2a3/common.hpp`` and ``npu/a5/common.hpp``,
 * which agree). Anything else is a *quantization*: an INT32 accumulator reaching
 * FP16 or INT8 is a dequant/requant needing a scale, so from INT32 only INT32
 * leaves unchanged.
 *
 * @param accumulator Accumulator element type (FP32 or INT32)
 * @param out Requested destination element type
 * @return true when the FIXPIPE can produce @p out from @p accumulator unscaled
 */
bool CubeWritebackSupportsDataType(DataType accumulator, DataType out);

/// Validate the boxed Acc-to-Mat descriptor and channel coverage.
void ValidateFixpipeMatWriteback(const TileTypePtr& acc, const ExprPtr& scale_operand, DataType dtype,
                                 const Span& span, const std::string& op_name);

/// Check the native A5 per-column control buffer geometry.
void ValidateFixpipeScaleTile(const TileTypePtr& scale, const Span& span, const std::string& op_name);
bool SupportsA5FixpipeScale(DataType src, DataType dst, bool to_gm);

/// Return the packed scale operand of a vector FIXPIPE writeback. An ND
/// partition tuple occupies the same store slot and is not a scale.
[[nodiscard]] ExprPtr GetFixpipeScaleOperand(const CallPtr& call);

/// Return the optional FP32 multiplier or packed INT64/UINT64 scalar input of a FIXPIPE transfer.
[[nodiscard]] ExprPtr GetFixpipeScalarOperand(const CallPtr& call);

/// True for scalar INT64/UINT64 control words or packed per-column words in FBUF.
[[nodiscard]] bool HasPackedFixpipeControl(const CallPtr& call);
[[nodiscard]] bool HasFixpipeScale(const CallPtr& call);

/// Validate a per-column FIXPIPE writeback, including the packed scale geometry.
void ValidateFixpipeVectorWriteback(const TileTypePtr& acc, const TileTypePtr& scale, DataType dtype,
                                    bool to_gm, const Span& span, const std::string& op_name,
                                    std::optional<int64_t> window_end = std::nullopt);

/**
 * @brief Does an Acc -> Mat writeback of this shape go through the fix-pipe?
 *
 * Unlike the Acc -> GM store, which is always the fix-pipe because nothing else
 * reads L0C, an Acc -> Mat ``tile.assemble`` has two lowerings. A *converting*
 * one is ``pto.tinsert``, the fix-pipe drain; a same-dtype one is
 * ``pto.subview`` + an MTE1 ``pto.tmov``, which never touches the fix-pipe and
 * so cannot carry a ``pre_quant`` scale or a ``pre_relu`` activation.
 *
 * Both the emitter and ``FixpipeEpilogueValid`` ask this one question rather
 * than each re-deriving the condition: when they disagreed, an epilogue on a
 * same-dtype assemble passed verification and then tripped the emitter's own
 * internal check — a user-reachable internal error.
 *
 * @param accumulator Source (Acc) element type
 * @param target Destination (Mat) element type
 * @param has_pre_quant Whether the writeback carries a scale, which selects the
 *                      quantizing form of the instruction on its own
 * @return true when the writeback lowers to the fix-pipe ``pto.tinsert``
 */
bool CubeMatWritebackUsesFixpipe(DataType accumulator, DataType target, bool has_pre_quant);

/**
 * @brief Name the scaled conversion a rejected Acc writeback pair would need
 *
 * The pairs `CubeWritebackSupportsDataType` rejects are not all the same kind of
 * conversion, and FIXPIPE's scaled modes are directional: an integer accumulator
 * reaching a float destination is a *dequantization* (`DEQF16`), a float
 * accumulator reaching an integer one is a *quantization* (`QF322B8_PRE`), and
 * integer to a narrower integer is a *requantization* (`REQ8`). All three carry
 * a scale, which is what a plain matmul or store has nowhere to put -- but a
 * diagnostic that calls every one of them a dequantization is wrong for two of
 * the three. Call this only for a pair `CubeWritebackSupportsDataType` rejects.
 *
 * @param accumulator Accumulator element type (FP32 or INT32)
 * @param out Requested destination element type
 * @return "a dequantization", "a quantization", or "a requantization"
 */
const char* DescribeCubeWritebackScaledConversion(DataType accumulator, DataType out);

/**
 * @brief Read the elements of a tuple-typed operand
 *
 * A ``MakeTuple`` operand yields its elements directly, which preserves the
 * ``ConstInt``s the arithmetic analyzer needs to fold. Any other tuple
 * expression is only reachable element-wise, through a ``TupleGetItemExpr``
 * projection.
 *
 * @param tuple_expr A tuple-typed operand
 * @param rank Arity of the tuple. Used only for a runtime tuple, whose elements are
 *             projected one by one; a ``MakeTuple`` already carries its own elements.
 * @return One expression per tuple element
 */
std::vector<ExprPtr> ExtractTupleElements(const ExprPtr& tuple_expr, size_t rank);

/// A rectangular slice preserves the parent's physical stride on every retained
/// axis. Rank-changing reinterprets and blocked layouts have other addressing rules.
bool HasRectangularSliceStrides(const TensorTypePtr& parent, size_t window_rank, size_t offset_rank);

/**
 * @brief Whether the substrate under a window read trims an over-extent window
 *
 * This decides which extent has to lie inside the source, and therefore what a
 * non-clamping read is allowed to promise. It is a property of the machinery
 * beneath the operator, not of aliasing: what matters is whether an over-extent
 * window is trimmed for us, or reaches the hardware as written.
 */
enum class WindowReadKind {
  /// The substrate trims the window, so it may deliberately overhang the source
  /// and only the extent actually read has to fit.
  ///
  /// ``tensor.slice``: PTO codegen emits the view shape already clamped to
  /// ``min(shape, parent - offset)``, because the strided-Tensor runtime enforces
  /// ``offset + shape <= parent`` in ``ChipTensor::view``. A padded fixed-width window
  /// with an explicit ``valid_shape`` naming the real extent is the standard idiom.
  ///
  /// ``tile.load``: the DMA fetches only the valid extent, so the destination tile
  /// is free to be larger than the region that exists.
  kClampedWindow,
  /// Nothing trims the window, so all of it must lie inside the source.
  ///
  /// ``tile.slice`` lowers to ``pto.subview``, a pure view that does no bounds work,
  /// and ``tile.extract`` lowers to ISA TEXTRACT, whose bounds are hard. An on-chip
  /// window that overhangs is simply unrepresentable.
  kExactWindow,
};

/**
 * @brief Inputs to the shared window-read valid-region rule
 *
 * All shape-like vectors are in source coordinates and must share one rank,
 * except ``requested_valid`` which may be empty to mean "no explicit request".
 */
struct WindowReadValidShapeParams {
  std::vector<ExprPtr> source_physical;  ///< Physical shape of the source
  /// Source valid shape, already resolved to the source rank by ``GetValidShape``
  /// / ``GetEffectiveTensorValidShape`` — never empty.
  std::vector<ExprPtr> source_valid;
  std::vector<ExprPtr> offsets;          ///< Window origin, in source coordinates
  std::vector<ExprPtr> window;           ///< Physical shape of the result window
  std::vector<ExprPtr> requested_valid;  ///< Explicit valid request; empty means "none"
  WindowReadKind kind = WindowReadKind::kExactWindow;
  bool clamp = false;   ///< Sanction a ragged window that crosses the source edge
  std::string op_name;  ///< Operator name, used in diagnostics
  /// Way out, appended to a physical-bounds rejection. Reads that can clamp point
  /// the caller at ``clamp=True``; an on-chip tile window, which nothing can
  /// clamp, has to say so instead of naming an option it does not have.
  std::string bounds_remedy;
  Span span = Span::unknown();
  /// Materialize ``min(requested_valid, available)`` when their ordering is
  /// symbolic. The caller must ensure every symbol in the resulting runtime
  /// expression is bound in the generated function.
  bool materialize_symbolic_intersection = false;
};

/**
 * @brief Derive the valid region of a window read
 *
 * Implements the one rule shared by every window read, per dimension:
 *
 * ```text
 * available    = clamp(source_valid - offset, 0, window)
 * result_valid = min(requested_valid, available)
 * ```
 *
 * so a read can never widen beyond the source valid region, the requested valid
 * region, or the result window.
 *
 * **The non-clamping contract.** A read with ``clamp == false`` asserts that its
 * window lies inside the source: ``offset[i] + extent[i] <= source_physical[i]``,
 * where ``extent`` is the whole window for ``kExactWindow``, and the extent actually
 * read (the explicit valid request, when given) for ``kClampedWindow``.
 * Provable violations are rejected here; relations that stay symbolic are taken
 * on trust, because that inequality *is* the operator's precondition. Under it a
 * fully-valid source yields a fully-valid window, so the clamp collapses to the
 * window and no guard expression is built — an in-bounds read of an unpadded
 * source keeps the shape it had before this rule existed. Pass ``clamp = true``
 * to drop the assertion and clamp the valid region to the source edge instead,
 * which is how a sanctioned ragged tail is expressed.
 *
 * Expressions are built proof-first: a term is emitted only when the arithmetic
 * analyzer cannot already settle the comparison, and every term is simplified, so
 * constant arithmetic folds and no redundant ``min`` / ``max`` nesting survives.
 *
 * @param params Window-read description; see WindowReadValidShapeParams
 * @return The result valid shape, one extent per window dimension
 * @throws pypto::ValueError on rank mismatch, provably negative offset, or a
 *         provable physical-bounds violation of a non-clamping read
 */
std::vector<ExprPtr> InferWindowReadValidShape(const WindowReadValidShapeParams& params);

/**
 * @brief Derive the full-rank valid region of a tensor.slice window
 *
 * This is the shared tensor.slice validity rule used by type deduction and
 * tensor-to-tile lowering before any ``drop_dims`` axes are erased. When the
 * slice window uses the source rank, it intersects the requested valid region
 * with the source validity. Lower-rank reinterpret views retain their explicit
 * validity because their axes do not map directly to source coordinates.
 *
 * @param source_type Source tensor type
 * @param full_shape Slice window shape before rank reduction
 * @param offsets Slice window offsets in source coordinates
 * @param requested_valid Explicit full-rank valid shape; empty means none
 * @param clamp Whether the slice may clamp a window crossing the source edge
 * @param span IR source location used in diagnostics
 * @return Full-rank valid shape before applying ``drop_dims``
 */
std::vector<ExprPtr> InferTensorSliceFullValidShape(const TensorType& source_type,
                                                    const std::vector<ExprPtr>& full_shape,
                                                    const std::vector<ExprPtr>& offsets,
                                                    const std::vector<ExprPtr>& requested_valid, bool clamp,
                                                    const Span& span);

/**
 * @brief Return the effective valid shape of a tensor type
 *
 * Falls back to the physical shape when no explicit valid shape is set, matching
 * ``GetValidShape`` for tiles.
 */
const std::vector<ExprPtr>& GetEffectiveTensorValidShape(const TensorType& type);

/**
 * @brief Reject ``drop_dims`` axes that do not carry provably unit validity
 *
 * Rank reduction erases an axis, so the axis must have nothing left to say: its
 * post-intersection valid extent must be provably one. ``ParseSliceDropDims``
 * already requires a static unit *physical* extent; this is the validity-side
 * obligation, which only bites when a partial source or a clamp narrows the axis
 * below its physical extent.
 *
 * @param drop_dims Validated axes, ascending, indexing into ``valid_shape``
 * @param valid_shape Post-intersection valid shape, at full pre-reduction rank
 * @param op_name Operator name, used in diagnostics
 * @param span IR source location, reported when a dropped axis is rejected
 * @throws pypto::ValueError when a dropped axis is not provably one
 */
void ValidateDropDimsValidExtents(const std::vector<int64_t>& drop_dims,
                                  const std::vector<ExprPtr>& valid_shape, const std::string& op_name,
                                  const Span& span);

/**
 * @brief Map an origin-anchored valid box through a reshape without widening
 *
 * A reshape is a zero-copy view, so it cannot invent data: the result's valid
 * region is the source's, expressed in the target shape. ``valid_shape`` can
 * only describe an origin-anchored box, so not every source region survives the
 * repartition, and the ones that do not are rejected rather than rounded up.
 *
 * ```text
 * 1. source fully valid                  -> new_shape
 * 2. source provably empty               -> all-zero box
 * 3. only full unit axes added / removed -> surviving axes map 1:1
 * 4. target cuts the buffer the same way -> box under new_shape
 * 5. otherwise                           -> reject
 * ```
 *
 * Cases 2 and 3 are exact because neither repartitions data: the empty set stays
 * empty under every reshape, and inserting or removing a provably-full physical
 * unit axis is a coordinate-only rank change that preserves an arbitrary
 * rectangle. Case 4 is the general rule, and for a static region it is *exact*:
 * it accepts a region if and only if some box under @p new_shape denotes the
 * very same flat cells. Tensor and tile reshape share this rule.
 *
 * Case 4 reads the region as the runs of elements it fills. Neighbouring source
 * axes belong to one run while the lower one is fully valid or the upper one is
 * pinned to a single coordinate; anywhere else the upper axis's stride survives
 * into the region and cuts it. Each run holds a flat prefix of its own volume,
 * so the region maps exactly when @p new_shape groups its own dimensions into
 * the same runs and each run's prefix falls on a dimension boundary there. A
 * flat prefix of the whole buffer is the one-run case; ``[2, 2, 2]`` valid
 * ``[2, 1, 2]`` is the two-run case ``2 | 4``, which ``[2, 4]`` spells as valid
 * ``[2, 2]`` and ``[8]`` cannot spell at all.
 *
 * Case 4 is the only one that reasons about flat positions, so it is the only
 * one that depends on storage order. Pass @p row_major_contiguous false for a
 * source whose elements are not laid out row-major (a ``col_major`` tile, a
 * ``DN`` / ``NZ`` tensor) and a partial region that needs case 4 is rejected
 * rather than mapped against the wrong flat order. Cases 1-3 relabel axes
 * without consulting flat positions and hold under any layout.
 *
 * A symbolic extent narrows what case 4 can prove, but does not by itself
 * reject: *any* run may carry a symbolic **valid** extent through unchanged,
 * onto a target dimension of its own run whose step is exactly that run's
 * trailing volume. What has to be static is the **physical** geometry the region
 * is measured against -- the target extents, the extents below each run's free
 * axis, the free axis itself on the symbolic path (its dimension has to be
 * provably wide enough), and, once the region cuts into more than one run, each
 * run's volume. Anything less is rejected rather than guessed.
 *
 * @param src_valid Effective valid shape of the source, resolved by ``GetValidShape``
 * @param in_shape Physical shape of the source, same rank as @p src_valid
 * @param new_shape Physical shape of the result
 * @param row_major_contiguous Whether the source's elements are stored row-major
 * @param span IR source location, reported when the region is rejected
 * @param op_name Operator name, used in diagnostics
 * @return The result valid shape, one extent per target dimension
 * @throws pypto::ValueError when ``valid_shape`` cannot represent the reshaped
 *         region, or when a partial region meets a dynamic extent it cannot map
 */
std::vector<ExprPtr> ComputeReshapeValidShape(const std::vector<ExprPtr>& src_valid,
                                              const std::vector<ExprPtr>& in_shape,
                                              const std::vector<ExprPtr>& new_shape,
                                              bool row_major_contiguous, const Span& span,
                                              const std::string& op_name);

/**
 * @brief Reject a reduction whose input is empty on some axis
 *
 * A reduction consumes its input's *valid* region: the backend kernels bound their loops by the
 * source's valid_row / valid_col, so a partially valid axis reduces over exactly the real cells
 * and never reads padding. The one input they cannot handle is an empty one — they assert that
 * valid_row and valid_col are both non-zero — and an empty region also leaves max/min with no
 * identity to return. Catching it here turns a hardware assert into a compile-time error.
 *
 * Only a provably zero extent rejects; an unproved symbolic extent is accepted, matching the
 * standing verifier rule for unknown symbolic bounds.
 *
 * @param valid Effective valid shape of the reduction input
 * @param op_name Operator name used in diagnostics
 * @param span Source location of the reduction input, reported on failure
 */
void CheckReductionInputNonEmpty(const std::vector<ExprPtr>& valid, const std::string& op_name,
                                 const Span& span);

/**
 * @brief What a write is allowed to move, and therefore what has to fit in the target
 *
 * The dual of ``WindowReadKind``: a read asks which extent must lie inside the
 * source, a write asks which extent must lie inside the target. As there, this is
 * a property of the substrate beneath the operator, not of aliasing.
 */
enum class WriteBoundsKind {
  /// The whole physical source is written, so all of it must fit.
  ///
  /// ``tile.assemble`` lowers to ``pto.tinsert``, which copies the source subview
  /// wholesale; nothing consults a valid extent, so a source allocation that
  /// overhangs the target corrupts memory past the target.
  kExactSubview,
  /// Only the source's effective valid region is transferred, so only that has to
  /// fit and a larger physical source allocation is harmless.
  ///
  /// ``tensor.assemble`` and ``tile.store`` move data by DMA over the valid
  /// extent, which is the standard idiom for a padded fixed-width staging buffer
  /// holding a short tail.
  kValidRegionTransfer,
};

/**
 * @brief Inputs to the shared write valid-region union rule
 *
 * All shape-like vectors are in target coordinates and must share one rank.
 */
struct WriteValidShapeUnionParams {
  std::vector<ExprPtr> target_physical;  ///< Physical shape of the target
  /// Target valid shape, already resolved by ``GetValidShape`` /
  /// ``GetEffectiveTensorValidShape`` — never empty.
  std::vector<ExprPtr> target_valid;
  std::vector<ExprPtr> source_physical;  ///< Physical shape of the source
  /// Source valid shape, already resolved — never empty. This is the extent
  /// actually written, and the rectangle whose union with the target is proven.
  std::vector<ExprPtr> source_valid;
  std::vector<ExprPtr> offsets;  ///< Write origin, in target coordinates
  WriteBoundsKind kind = WriteBoundsKind::kExactSubview;
  std::string op_name;  ///< Operator name, used in diagnostics
  /// Way out, appended to a physical-bounds rejection. An overhang is most often
  /// a coordinate-system mismatch rather than an arithmetic slip — a tile read
  /// through a transposing view and written back to an untransposed destination
  /// overflows on one axis while under-filling the other — so each write says how
  /// its own substrate wants to be addressed instead of only reporting the sum.
  std::string bounds_remedy;
  Span span = Span::unknown();
};

/**
 * @brief Derive the valid region left behind by a write, when it is representable
 *
 * A valid shape names one origin-anchored rectangle, so the region after a write
 * is expressible only when the union of the target's rectangle and the written
 * one is itself an origin-anchored rectangle. The bounding candidate is
 *
 * ```text
 * out_valid[i] = min(shape[i], max(target_valid[i], offset[i] + source_valid[i]))
 * ```
 *
 * and this returns it only where that union is *provably* exactly that rectangle.
 *
 * **Why the proof is needed.** Returning the target's full shape after a partial
 * write lets a later store push padding out as real data; returning only the
 * source discards real data the target already held. Both are silent. Writing
 * `W = ∏[o[i], o[i]+s[i])` into `T = ∏[0, t[i])`, the candidate rectangle covers
 * `T ∪ W` exactly in these cases, which are what this accepts:
 *
 * - the written region is empty — the write is a no-op and the target stands;
 * - the target is empty — the result is the source, provided it sits at the origin;
 * - the written region lies inside the target — the target stands (a fully valid
 *   target is this case, so it stays fully valid);
 * - the target lies inside an origin-anchored written region — the source stands;
 * - the write grows exactly one dimension `d` and abuts what is already there
 *   (`offset[d] <= target_valid[d]`, so no gap opens), while every other dimension
 *   spans the target exactly (`offset[i] == 0` and `source_valid[i] == target_valid[i]`).
 *   Anything less on a passenger dimension leaves the new slab narrower than the
 *   region it extends — an L-shape, which no valid shape can name.
 *
 * Growth in two or more dimensions at once, a gap, a mismatched passenger
 * dimension, and any of these relations left unproven all reject rather than
 * widen. Extents are compared with the tri-state proof vocabulary, so symbolic
 * appends stated by structural equality (`t = [k, 128]`, `s = [m, 128]` at
 * `[k, 0]` yields `[k + m, 128]`) are accepted while unrelated symbols are not.
 *
 * Expressions are built through the same proof-first helpers the window-read rule
 * uses, so constant arithmetic folds and no redundant ``min`` / ``max`` nesting
 * reaches a type.
 *
 * @param params Write description; see WriteValidShapeUnionParams
 * @return The target's valid shape after the write, one extent per dimension
 * @throws pypto::ValueError on rank mismatch, a provably negative offset, a
 *         provable physical-bounds violation, or a union that is not provably an
 *         origin-anchored rectangle
 */
std::vector<ExprPtr> InferWriteValidShapeUnion(const WriteValidShapeUnionParams& params);

/**
 * @brief Check if a dimension is broadcastable to another
 *
 * A dimension is broadcastable if:
 * - It's equal to the target dimension
 * - It's a constant 1
 * - The target dimension is a constant 1
 *
 * @param source_dim Source dimension
 * @param target_dim Target dimension
 * @return true if source can be broadcast to target
 */
bool IsBroadcastable(const ExprPtr& source_dim, const ExprPtr& target_dim);

/**
 * @brief Format a shape vector as a string for error messages
 *
 * Converts a shape (vector of ExprPtr) to a human-readable string.
 * Each dimension is printed using PythonPrint via operator<<.
 *
 * Examples:
 * - [ConstInt(64), ConstInt(128)] -> "[64, 128]"
 * - [ConstInt(64), Var("N")] -> "[64, N]"
 * - [BinaryOp(Var("M"), *, ConstInt(2))] -> "[M * 2]"
 * - [] -> "[]"
 *
 * @param shape Shape vector to format
 * @return String representation of the shape
 */
std::string FormatShape(const std::vector<ExprPtr>& shape);

/**
 * @brief Propagate layout/config metadata from a source TileType's tile_view into a new TileView
 *
 * Many tile ops preserve the layout properties of their primary input. This helper copies
 * the metadata those operations preserve, avoiding repeated inline checks.
 *
 * @param dst Destination TileView (valid_shape should already be set)
 * @param src Source TileType whose tile_view properties are inherited
 */
inline void InheritTileViewLayout(TileView& dst, const std::shared_ptr<const TileType>& src) {
  // Use the effective view: under canonicalization an implicit view is stored
  // as nullopt, but the inheritance still needs to see the resolved layout.
  const TileView eff = tile_view_semantics::GetEffectiveTileView(*src);
  dst.blayout = eff.blayout;
  dst.slayout = eff.slayout;
  dst.pad = eff.pad;
  dst.compact = eff.compact;
}

/// L0C's fractal row block. `mad` rounds its M up to this, and a compact reader recomputes the
/// N-fractal stride as `ceil(validRow/16)*16`.
constexpr int64_t kAccFractalRows = 16;

/**
 * @brief Would the compact and non-compact readings of an Acc tile use the same N-fractal pitch?
 *
 * `StampCompactForNarrowedAccRows` stamps whenever equality is not *proven*, which is the safe
 * direction for a stamper: a compact tile whose valid rows fill the box recomputes the stride it
 * would have read from `Rows` anyway. Checks need the other direction — they may only reject a tile
 * whose two readings genuinely differ, or they fail legal IR. The readings differ unless
 * `ceil(validRow/16)*16 == Rows`, which holds when the valid rows fill the box and, for a
 * single-fractal-block box, for *every* extent it can hold: a `[16, N]` gemv accumulator valid to
 * one row still packs to 16.
 *
 * @param valid_rows Valid row extent (may be dynamic)
 * @param physical_rows Physical row extent
 * @return true when the two pitches provably coincide, so the compact flag cannot change a reader
 */
inline bool AccPitchesCoincide(const ExprPtr& valid_rows, const ExprPtr& physical_rows) {
  if (ProveValidExtentEqual(valid_rows, physical_rows) == ProofResult::kTrue) {
    return true;
  }
  auto physical_const = As<ConstInt>(physical_rows);
  if (!physical_const) {
    return false;
  }
  if (auto valid_const = As<ConstInt>(valid_rows)) {
    const int64_t packed = (valid_const->value_ + kAccFractalRows - 1) / kAccFractalRows * kAccFractalRows;
    return packed == physical_const->value_;
  }
  return physical_const->value_ == kAccFractalRows;
}

/**
 * @brief Stamp PTO's compact mode on an L0C view whose valid rows may be narrower than its
 *        physical rows
 *
 * `mad` lays a matrix product out in L0C with an N-fractal stride of ceil(M/16)*16, where M is
 * the *valid* row count of the L0A operand (pto-isa `TMatmul.hpp`:
 * `uint16_t m = aMatrix.GetValidRow()`). Every Acc reader instead derives its stride from the
 * tile's compile-time physical `Rows` unless the tile is compact, in which case it recomputes
 * ceil(validRow/16)*16 — exactly the stride `mad` wrote at (`tstore_common.hpp`,
 * `TStoreAccNz2nd` and siblings). A narrowed accumulator that is not compact is therefore read
 * back at a different pitch than it was written at, silently scrambling every N-fractal above
 * the first (issue #2470). This mirrors the L0A/L0B stamping `tile.extract` gained for #2232.
 *
 * Only the row extent decides this: every Acc stride the ISA derives is a function of `validRow`
 * alone, so a narrowed *column* extent leaves writer and reader in agreement and keeps the
 * historical non-compact form.
 *
 * Stamps whenever equality is not *proven*, so an undecidable symbolic extent is treated as
 * narrowed. That is the safe direction: a compact tile whose valid rows happen to fill the box
 * recomputes the same stride it would have read from `Rows`.
 *
 * @param dst Accumulator TileView to stamp (valid_shape must already be set)
 * @param physical_shape The accumulator's physical shape
 */
inline void StampCompactForNarrowedAccRows(TileView& dst, const std::vector<ExprPtr>& physical_shape) {
  if (dst.valid_shape.empty() || physical_shape.empty()) {
    return;
  }
  if (ProveValidExtentEqual(dst.valid_shape[0], physical_shape[0]) != ProofResult::kTrue) {
    dst.compact = CompactMode::normal;
  }
}

/// A5 MX accepts either E4M3FN or E5M2 on each FP8 data operand.
[[nodiscard]] inline bool IsMxFp8DataType(const DataType& dtype) {
  return dtype == DataType::FP8E4M3FN || dtype == DataType::FP8E5M2;
}

/// Matrix arithmetic uses logical value extents; packed FP4 tile types store
/// byte-carrier extents along the contiguous layout axis. Requires rank two.
[[nodiscard]] std::vector<ExprPtr> GetMatmulLogicalShape(const TileTypePtr& tile,
                                                         bool use_valid_shape = false);

namespace detail {

/**
 * @brief Resolve an effective valid shape: the explicit @p valid when set, else @p physical
 *
 * Callers index the result by physical axis, so a rank-mismatched valid_shape would read out of
 * bounds. The bounds verifier reports this as kRankMismatch, but it only runs over an already-built
 * program — the type is constructed long before that, so reject it here.
 */
inline std::vector<ExprPtr> ResolveValidShape(const std::vector<ExprPtr>& valid,
                                              const std::vector<ExprPtr>& physical,
                                              const std::string& type_kind) {
  if (valid.empty()) {
    return physical;
  }
  CHECK(valid.size() == physical.size())
      << type_kind << " valid_shape rank (" << valid.size() << ") must match the physical shape rank ("
      << physical.size() << "): valid_shape " << FormatShape(valid) << " vs shape " << FormatShape(physical);
  return valid;
}

}  // namespace detail

/**
 * @brief Return the source tile's effective valid_shape, falling back to its static shape.
 *
 * Same-shape elementwise tile ops (tile.neg, tile.muls, tile.cast, ...) must propagate
 * the input's runtime valid_shape onto their result so that downstream codegen emits
 * matching validRow/validCol for src and dst. Without this propagation, a result built
 * from `tile_type->shape_` re-expands to the full allocation shape and the lowered
 * intrinsic receives mismatched valid extents (see issue #1370).
 *
 * @param tile_type Source TileType
 * @return The TileView::valid_shape if set, otherwise the static shape
 */
inline std::vector<ExprPtr> GetValidShape(const std::shared_ptr<const TileType>& tile_type) {
  if (!tile_type->tile_view_) {
    return tile_type->shape_;
  }
  return detail::ResolveValidShape(tile_type->tile_view_->valid_shape, tile_type->shape_, "TileType");
}

/**
 * @brief Return the source tensor's effective valid_shape, falling back to its static shape.
 *
 * Tensor counterpart of the TileType overload above. An unset or empty valid_shape means
 * "fully valid", so tensor ops resolve it to the physical shape before propagating it onto
 * a result. A DistributedTensorType binds here too: an op that reads a window as this rank's
 * local memory sees the same effective valid region.
 *
 * @param tensor_type Source TensorType
 * @return The TensorView::valid_shape if set, otherwise the static shape
 */
inline std::vector<ExprPtr> GetValidShape(const std::shared_ptr<const TensorType>& tensor_type) {
  if (!tensor_type->tensor_view_) {
    return tensor_type->shape_;
  }
  return detail::ResolveValidShape(tensor_type->tensor_view_->valid_shape, tensor_type->shape_, "TensorType");
}

/**
 * @brief The scalar element type `pto.tsels` pairs with a given source dtype.
 *
 * PTOAS spells the TSELS scalar operand with the same-width *signed* type for an
 * unsigned source, preserving the bit pattern. Both `tile.sels`' type deduction
 * and the `tile.select` lowering that synthesizes the operand must agree.
 */
inline DataType GetTselsScalarDataType(DataType src_dtype) {
  if (src_dtype == DataType::UINT8) return DataType::INT8;
  if (src_dtype == DataType::UINT16) return DataType::INT16;
  if (src_dtype == DataType::UINT32) return DataType::INT32;
  return src_dtype;
}

/**
 * @brief Whether two physical shapes are provably identical, dimension by dimension.
 *
 * Stricter than `BroadcastShapes`: no size-1 dimension is stretched. Use it where
 * an operator reads its operands element-wise and the hardware cannot broadcast.
 */
inline bool PhysicalShapesEqual(const std::vector<ExprPtr>& lhs, const std::vector<ExprPtr>& rhs) {
  if (lhs.size() != rhs.size()) return false;
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (!DimensionsEqual(lhs[i], rhs[i])) return false;
  }
  return true;
}

/**
 * @brief Whether two valid-extent vectors are provably identical.
 *
 * Valid extents can be symbolic, so they go through `ProveValidExtentEqual`
 * rather than the structural `DimensionsEqual` used for physical dimensions.
 */
inline bool ValidExtentsEqual(const std::vector<ExprPtr>& lhs, const std::vector<ExprPtr>& rhs) {
  if (lhs.size() != rhs.size()) return false;
  for (size_t i = 0; i < lhs.size(); ++i) {
    if (ProveValidExtentEqual(lhs[i], rhs[i]) != ProofResult::kTrue) return false;
  }
  return true;
}

/**
 * @brief Whether element-indexed tile inputs have compatible valid regions under broadcasting.
 *
 * Axes align from the right, as in BroadcastShapes. A physical singleton may
 * broadcast only if its element is valid; other aligned axes must have provably
 * equal valid extents. Physical broadcast compatibility is checked separately
 * by the operator's type deduction. Packed predicate carriers and insertion
 * windows have different read contracts and must not use this comparison.
 */
bool BroadcastValidRegionsAgree(const TileType& lhs, const TileType& rhs);

/**
 * @brief Whether `cond_type` is the packed predicate mask for a `mask_model`.
 *
 * `tile.select` accepts exactly one condition form: the `tile.cmp` / `tile.cmps`
 * result type, `[M, roundup(ceil(N/8), 32)] UINT8` with
 * `valid_shape[1] = ceil(valid_N/8)`. Both the op's type deduction and the
 * LowerCompositeOps rule ask this one predicate, so they cannot disagree.
 *
 * It deliberately does **not** also accept a plain value condition ("truth is
 * element != 0"). A packed mask's valid extent counts carrier *bytes* while a
 * value tile's counts *elements*, so the two are different units that can match
 * by coincidence — e.g. a `[M, 32]` UINT8 mask over a fully valid source has
 * valid `[M, 4]`, which is indistinguishable from a `[M, 32]` value tile that
 * happens to have 4 valid columns. Classifying by geometry therefore cannot be
 * made sound, and guessing wrong silently re-compares the mask's carrier bytes
 * instead of using its packed bits. Callers who hold a 0/1 value convert it
 * explicitly with `tile.cmps(value, 0, cmp_type=1)`.
 *
 * @param cond_type  Condition operand's TileType
 * @param mask_model Mask type built from the result via MakePackedPredicateTileType
 */
inline bool IsPackedPredicateMask(const std::shared_ptr<const TileType>& cond_type,
                                  const std::shared_ptr<const TileType>& mask_model) {
  return cond_type->dtype_ == mask_model->dtype_ &&
         PhysicalShapesEqual(cond_type->shape_, mask_model->shape_) &&
         ValidExtentsEqual(GetValidShape(cond_type), GetValidShape(mask_model));
}

/**
 * @brief Build the TensorType for a freshly computed (non-alias) tensor result.
 *
 * A computed tensor is a new allocation rather than a view of its source, so it carries only
 * the metadata describing its own contents: the default layout, no stride, no padding, no
 * source memref — and its own valid region. A valid_shape equal to the physical shape is fine:
 * the TensorType constructor canonicalizes redundant full validity away, so a fully valid result
 * ends up with no explicit view at all.
 *
 * @param shape Result physical shape
 * @param dtype Result element type
 * @param valid_shape Result effective valid shape
 */
inline TypePtr MakeFreshTensorType(std::vector<ExprPtr> shape, DataType dtype,
                                   std::vector<ExprPtr> valid_shape) {
  TensorView view;
  view.valid_shape = std::move(valid_shape);
  return std::make_shared<TensorType>(std::move(shape), dtype, std::nullopt,
                                      std::make_optional(std::move(view)));
}

/// Validate shared tensor/tile cast attributes and return the destination dtype.
/// Accepts DataType or an integer code without truncating out-of-range codes.
/// Checks rounding and saturation through their existing IR semantic helpers.
DataType ValidateCastAttributes(const std::vector<std::pair<std::string, std::any>>& kwargs,
                                DataType source_dtype, const std::string& op_name, const Span& span);

/// Compare cast extents in logical elements, expanding packed FP4 carriers.
/// Supports ND and DN tensor/tile descriptors and arithmetic equality.
bool CastExtentsEqual(const ShapedTypePtr& source, const ShapedTypePtr& result,
                      const std::vector<ExprPtr>& source_extents, const std::vector<ExprPtr>& result_extents);

/// Packed FP4 ↔ a wider element type is a 2:1 last-axis conversion.
inline bool IsFp4PackedCastGeometryChange(DataType src, DataType dst) {
  return (src.IsPackedFp4() && !dst.IsPackedFp4()) || (!src.IsPackedFp4() && dst.IsPackedFp4());
}

/// The A5 FP4 narrowing instruction implements the five ordinary rounding modes.
/// ODD has no FP4 encoding; the ISA fallback would silently round to nearest-even.
inline void ValidatePackedFp4CastMode(DataType target_dtype, int mode, const Span& span) {
  constexpr int kCastModeOdd = 6;
  CHECK_SPAN(!target_dtype.IsPackedFp4() || mode != kCastModeOdd, span)
      << "cast to packed FP4 does not support mode=odd; use rint, round, floor, ceil, or trunc";
}

/// Scale last-axis extents for casts between either packed FP4 carrier format and a
/// wider element type.
/// Packing requires complete pairs: static positive even extents or a symbolic
/// extent whose divisibility by two is provable (for example 2 * valid_cols).
inline std::vector<ExprPtr> AdjustPackedFp4CastLastDim(std::vector<ExprPtr> dims, DataType src, DataType dst,
                                                       const Span& span) {
  if (dims.empty()) return dims;
  if (src.IsPackedFp4() && !dst.IsPackedFp4()) {
    if (auto extent = As<ConstInt>(dims.back())) {
      dims.back() = std::make_shared<ConstInt>(extent->value_ * 2, DataType::INDEX, span);
    } else {
      dims.back() = MakeMul(dims.back(), std::make_shared<ConstInt>(2, DataType::INDEX, span), span);
    }
  } else if (!src.IsPackedFp4() && dst.IsPackedFp4()) {
    if (auto extent = As<ConstInt>(dims.back())) {
      CHECK_SPAN(extent->value_ > 0 && extent->value_ % 2 == 0, span)
          << "cast to packed FP4 requires a positive even last dimension, got " << extent->value_;
      dims.back() = std::make_shared<ConstInt>(extent->value_ / 2, DataType::INDEX, span);
    } else {
      const auto two = std::make_shared<ConstInt>(2, DataType::INDEX, span);
      const auto zero = std::make_shared<ConstInt>(0, DataType::INDEX, span);
      CHECK_SPAN(DimensionsEqual(MakeFloorMod(dims.back(), two, span), zero), span)
          << "cast to packed FP4 requires a static positive even last dimension or a provably even "
             "dynamic extent; express complete pairs as 2 * carrier_count";
      dims.back() = MakeFloorDiv(dims.back(), two, span);
    }
  }
  return dims;
}

inline std::vector<ExprPtr> RowMajorStridesFromShape(const std::vector<ExprPtr>& shape, const Span& span) {
  if (shape.empty()) return {};
  std::vector<ExprPtr> strides(shape.size());
  strides.back() = std::make_shared<ConstInt>(1, DataType::INDEX, span);
  for (int i = static_cast<int>(shape.size()) - 2; i >= 0; --i) {
    const size_t dim = static_cast<size_t>(i);
    auto next_extent = As<ConstInt>(shape[dim + 1]);
    auto next_stride = As<ConstInt>(strides[dim + 1]);
    if (next_extent && next_stride) {
      strides[dim] =
          std::make_shared<ConstInt>(next_stride->value_ * next_extent->value_, DataType::INDEX, span);
    } else {
      strides[dim] = MakeMul(strides[dim + 1], shape[dim + 1], span);
    }
  }
  return strides;
}

/// Packed FP4 ↔ wider-type casts allocate a fresh dense result. Rebuild
/// contiguous row-major strides from @p dst_shape; never scale source strides
/// (a non-contiguous source would otherwise produce a wrong pitch, e.g. [64,1]
/// unpacking to [128,1] instead of [64,1]).
inline std::vector<ExprPtr> AdjustPackedFp4CastStrides(std::vector<ExprPtr> src_strides,
                                                       const std::vector<ExprPtr>& dst_shape, DataType src,
                                                       DataType dst, const Span& span) {
  if (!IsFp4PackedCastGeometryChange(src, dst) && !(src.IsPackedFp4() && dst.IsPackedFp4())) {
    return src_strides;
  }
  return RowMajorStridesFromShape(dst_shape, span);
}

/// Compiler-internal helper to infer callee type-variable bindings from actual
/// argument shapes and view metadata. Does not enforce cross-argument equality:
/// inline expansion preserves each actual argument's own type.
std::unordered_map<const Var*, ExprPtr> DeduceCallTypeBindings(const std::vector<VarPtr>& callee_params,
                                                               const std::vector<ExprPtr>& args);

/**
 * @brief Deduce return types for a cross-function call by substituting dynamic
 *        shape variables in the callee's return types with concrete values from
 *        the actual call arguments.
 *
 * Builds a mapping from Var dimensions in callee param types to the
 * corresponding metadata expressions in actual arg types, then substitutes
 * those Vars in each return type. Handles TensorType, DistributedTensorType,
 * TileType, and TupleType recursively, including expressions nested in shapes
 * and view metadata.
 *
 * @param callee_params  Callee function parameter variables
 * @param args           Actual call argument expressions
 * @param return_types   Callee's declared return types
 * @param is_inline      Whether the call will be expanded before lowering.
 *                       Conflicting generic Tile physical dimensions stay
 *                       provisional until expansion recovers each actual type.
 * @return Substituted return types (unchanged if no dynamic vars found)
 */
std::vector<TypePtr> DeduceCallReturnType(const std::vector<VarPtr>& callee_params,
                                          const std::vector<ExprPtr>& args,
                                          const std::vector<TypePtr>& return_types, bool is_inline = false);

/**
 * @brief Parse and validate the optional ``drop_dims`` operand of a slice op.
 *
 * ``tensor.slice`` / ``tile.slice`` accept an optional trailing positional
 * argument listing axes to remove from the result type (numpy-style rank
 * reduction). The operand is a ``MakeTuple`` of ``ConstInt``; an empty tuple,
 * or a null operand, means "drop nothing". Every listed axis must be in
 * ``[0, full_shape.size())``, appear at most once, and select a statically
 * unit-sized dimension of ``full_shape`` — rank reduction only erases unit dims.
 *
 * @param drop_dims_arg The drop_dims operand, or nullptr if the op has no such argument.
 * @param full_shape The full (pre-reduction) slice shape.
 * @param op_name Operator name for error messages (e.g. "tensor.slice").
 * @return The validated axes in ascending order; empty when nothing is dropped.
 */
std::vector<int64_t> ParseSliceDropDims(const ExprPtr& drop_dims_arg, const std::vector<ExprPtr>& full_shape,
                                        const std::string& op_name);

/**
 * @brief Remove the axes in ``drop_dims`` (ascending, validated) from ``shape``.
 *
 * Returns ``shape`` unchanged when ``drop_dims`` is empty.
 */
std::vector<ExprPtr> ApplyDropDims(const std::vector<ExprPtr>& shape, const std::vector<int64_t>& drop_dims);

}  // namespace ir
}  // namespace pypto

#endif  // PYPTO_IR_TYPE_INFERENCE_H_
