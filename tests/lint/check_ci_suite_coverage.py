# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static closed-world AST gate ensuring every test belongs to a CI suite or explicit omission tier."""

import argparse
import ast
import itertools
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci.suites import SUITES, SuiteSpec  # noqa: E402

_ALL_ST_PLATFORMS: frozenset[str] = frozenset({"a2a3", "a5", "a2a3sim", "a5sim"})
_ALL_DOMAINS: tuple[str, ...] = ("host", "codegen", "a2a3", "a5", "a2a3sim", "a5sim")
_VALID_UNSCHEDULED_TIERS: frozenset[str] = frozenset({"daily", "manual", "quarantine"})
_A2A3_CODEGEN_EXCEPTIONS: frozenset[str] = frozenset(
    {"tests/st/codegen/torch/test_torch_codegen_paged_attention.py"}
)
_GENERIC_PLATFORM_NAMES: frozenset[str] = frozenset(
    {"PLATFORMS", "ONBOARD_PLATFORMS", "ALL_PLATFORM_IDS", "ONBOARD_PLATFORM_IDS"}
)
_BUILTIN_NAMED_PLATFORMS: dict[str, frozenset[str]] = {
    "SIM_PLATFORMS": frozenset({"a2a3sim", "a5sim"}),
    "SIM_PLATFORM_IDS": frozenset({"a2a3sim", "a5sim"}),
}

# Shrinking-only baseline of pre-existing unscheduled @a5 items (relative to tests/st/).
# Do NOT add new entries: schedule new tests in tests/ci/suites.py or use @pytest.mark.ci_unscheduled.
_LEGACY_A5_SPEC = """
distributed/collectives/test_l3_ccu_bf16_allgather.py
  test_ccu_bf16_allgather test_ccu_bf16_allgather_mixed_domains
distributed/test_l3_deferred_completion.py test_deferred_completion_a5_cross_rank_correctness
distributed/test_l3_host_comm_domain.py
  test_host_domain_local_mte test_host_domain_runtime_file_initialization
distributed/test_shared_domain.py test_shared_domain
harness/test_case_pipeline.py test_compile_mark_and_per_entry_platform_routing
runtime/cross_core/test_c2v_epilogue.py test_explicit_c2v_epilogue test_quantized_fifo_epilogue
runtime/cross_core/test_explicit_aiv_lane.py test_explicit_aiv_lane
runtime/cross_core/test_intra_block.py test_intra_block_payload_reuse test_intra_block_single_aiv
runtime/cross_core/test_resident_mat.py test_aiv_updates_resident_mat
runtime/external_kernel/test_cannbotdsl_runtime.py
  test_cannbotdsl_compute test_cannbotdsl_graph_cache_hit_replay_checks_standalone_bf16_view
  test_cannbotdsl_graph_checks_derived_bf16_view test_cannbotdsl_graph_producer_consumer_chain_rebinds
  test_cannbotdsl_graph_rebinds_native_operands test_cannbotdsl_jit_compute_chain
  test_cannbotdsl_jit_constexpr_layout test_cannbotdsl_runtime_chain
runtime/kernel/test_torch_capture.py test_torch_capture_execution
runtime/ops/test_a5_buffer_tokens.py
  test_l1_staging_slot_reuse test_matrix_fix_slot_reuse test_vector_slot_reuse
runtime/ops/test_auto_tile_matmul.py
  test_matmul_bias_m_only_bias_resident test_matmul_bias_mn_boundaries
  test_matmul_bias_mn_k_direct_store test_matmul_bias_mn_k_mat_scratch test_matmul_bias_nondivisor_k_tail
runtime/ops/test_bitwise_binary.py TestBitwiseBinaryFamily::test_bitwise_binary_a5
runtime/ops/test_c2v_fixpipe.py test_non_square_c2v
runtime/ops/test_dequant.py test_dequantization
runtime/ops/test_div.py TestTileDiv::test_a5_integer_dtypes
runtime/ops/test_fixpipe_epilogue.py
  test_a5_assemble_scaled test_a5_assemble_scaled_float8 test_acc_to_mat_scaled_relu
  test_assemble_last_uint16_nz_byte_block test_assemble_scaled_integer test_batched_scaled_store
  test_constant_scaled_assemble test_fixpipe_vector_extract test_packed_constant_move
  test_phased_mat_writebacks test_quantized_atomic_stores test_quantized_conv_store
  test_runtime_fp32_store test_runtime_int32_store test_runtime_scaled_assemble test_runtime_scaled_move
  test_scaled_assemble_before_tail_store test_scaled_extract_window test_scaled_move_fp32_acc_to_int8
  test_scaled_move_int32_acc_to_bf16 test_unboxed_mat_writebacks test_vector_scale_fixpipe
  test_vector_scale_gm
runtime/ops/test_fp4.py
  test_fp4_cast_runtime test_fp4_copy_runtime test_packed_fp4_dense_dn_runtime
  test_packed_fp4_dense_dn_tensor_runtime test_packed_fp4_raw_carrier_runtime test_unaligned_fp4_window_decode
runtime/ops/test_fp4_transfer.py
  test_packed_fp4_byte_alias_windows test_packed_fp4_carrier_transfers test_packed_fp4_fillpad_carriers
runtime/ops/test_gemv_mx.py test_gemv_mx_phased_and_biased test_matmul_mx_phased_and_biased
runtime/ops/test_matmul.py test_hf32_rounding_and_fp32_restoration
runtime/ops/test_matmul_nz.py
  test_matmul_nz_store test_quantized_nz_channels test_quantized_nz_scalar
  test_tstore_dynamic_acc_nz_window test_tstore_dynamic_nz_window test_tstore_matrix_windows
runtime/ops/test_matmul_phase.py test_quantized_partial_stores
runtime/ops/test_memref_slots.py test_slots_rotate_at_runtime
runtime/ops/test_mgather.py
  TestMgather::test_a5_column_vector_row_indices TestMgather::test_gm_to_mat_elem_accepts_oversized_scratch
runtime/ops/test_mscatter.py
  TestMscatterFP16_8x32::test_random_permutation TestMscatterFP16_8x32::test_sequential
  TestMscatterFP32_8x32::test_random_permutation TestMscatterFP32_8x32::test_reversed
  TestMscatterFP32_8x32::test_sequential TestMscatterFP32_8x32::test_strided
  TestMscatterINT32_8x32::test_reversed TestMscatterINT32_8x32::test_sequential
  TestMscatterLargeShape::test_fp16_random_permutation TestMscatterLargeShape::test_fp32_random_permutation
  TestMscatterLargeShape::test_fp32_sequential
runtime/ops/test_pipe_barrier.py
  test_all_barrier_orders_load_compute_store_on_device
  test_cube_pinned_barrier_stays_off_the_vector_kernel
  test_mte_barriers_order_load_compute_store_on_device
runtime/ops/test_prelu.py
  TestTilePrelu::test_a5_unused_placeholder_tmp TestTilePrelu::test_boundary_physical_shapes
runtime/ops/test_quant.py test_quant
runtime/ops/test_quant_coefficient_control_flow.py
  test_quant_coefficient_nested_window_through_control_flow test_row_quant_coefficient_control_flow
runtime/ops/test_quant_mixed_column_prefix.py test_ordinary_column_prefix_preserves_valid_rows
runtime/ops/test_quant_mx_extended.py
  test_canonical_axis1_quantization test_e5m2_quantization test_tensor_e5m2_quantization
runtime/ops/test_reg_convert_saturation.py
  test_bf16_to_fp16_tile_cast_restores_ctrl60_after_reg_convert
  test_mixed_reg_convert_and_bf16_to_fp16_tile_cast_in_same_kernel
  test_reg_convert_fp32_to_bf16_clears_inherited_ctrl test_reg_convert_fp32_to_fp16_clears_inherited_ctrl
  test_reg_convert_fp32_to_fp8_clears_inherited_ctrl test_reg_convert_fp32_to_int32_clears_inherited_ctrl
  test_reg_convert_source_mask_zeros_inactive_lanes
runtime/ops/test_reg_squeeze.py test_squeeze
runtime/ops/test_reinterpret_view.py
  test_fp4_byte_decode_offsets_and_reuse_are_bit_exact test_packed_fp4_byte_reshape_round_trip
runtime/ops/test_row_expand_add.py
  TestTensorRowExpandAdd::test_tensor_int8_lowering TestTileRowExpandAdd::test_a5_int8_optional_tmp
  TestTileRowExpandAdd::test_a5_int8_packed_optional_tmp TestTileRowExpandAdd::test_a5_int8_packed_without_tmp
  TestTileRowExpandAdd::test_a5_int8_without_tmp TestTileRowExpandAdd::test_a5_packed_optional_tmp
  TestTileRowExpandAdd::test_a5_packed_optional_tmp_with_combined_tail
  TestTileRowExpandAdd::test_a5_small_mismatched_tmp_placeholder
runtime/ops/test_select.py test_int8_selection_on_a5
runtime/ops/test_sels.py
  TestTileSels::test_a5_integer_scalar_dtypes TestTileSels::test_a5_unrestricted_tmp_placeholder
  TestTileSels::test_boundary_physical_shapes TestTileSels::test_source_and_mask_width_interactions
runtime/ops/test_subs.py TestTensorSubs::test_tensor_bf16_lowering TestTileSubs::test_a5_extra_dtypes
runtime/ops/test_trans.py TestTransposeColumnOperations::test_transpose_slice_assemble
runtime/ops/test_tri.py TestTri::test_a5_only_dtypes
runtime/scheduling/test_hbg_scalar_gm_visibility.py test_scalar_read_after_mte_publication
runtime/test_auto_sync_strategy.py test_tagged_loop_reuse_on_a5
runtime/test_fused_matmul_scatter.py test_padded_c2v_tail test_partitioned_matmul_gm_sync
runtime/vpto/test_alias_helper_sync.py test_complex_masked_alias_compilation
runtime/vpto/test_mixed_reg_onboard.py test_fifo_vf_ring_wrap_onboard
runtime/vpto/test_reg_interleave_onboard.py test_reg_interleave_onboard
runtime/vpto/test_simt_atomic_edges_onboard.py test_simt_atomic_edges
runtime/vpto/test_simt_atomic_regressions_onboard.py test_simt_atomic_regressions
runtime/vpto/test_simt_atomics_onboard.py test_simt_atomics
runtime/vpto/test_simt_collectives_onboard.py test_simt_collectives test_simt_compaction
runtime/vpto/test_simt_gm_copy_onboard.py test_simt_gm_copy
runtime/vpto/test_simt_interface_gaps_onboard.py test_simt_interface_gaps
runtime/vpto/test_simt_ir_onboard.py test_simt_integration test_simt_ir test_simt_strided
runtime/vpto/test_simt_math_onboard.py test_simt_math
runtime/vpto/test_vpto_vf_onboard.py test_production_build_cache_relocation
"""


def _parse_legacy_baseline(spec: str) -> frozenset[str]:
    cur_file, items = "", set[str]()
    for tok in spec.split():
        if tok.endswith(".py"):
            cur_file = f"tests/st/{tok}"
        else:
            items.add(f"{cur_file}::{tok}@a5")
    return frozenset(items)


LEGACY_UNSCHEDULED_BASELINE: frozenset[str] = _parse_legacy_baseline(_LEGACY_A5_SPEC)
MAX_LEGACY_BASELINE_COUNT: int = 148


@dataclass(frozen=True)
class _MarkerCall:
    name: str
    args: tuple[ast.expr, ...]
    keywords: tuple[ast.keyword, ...]
    lineno: int


@dataclass(frozen=True)
class _ParamRow:
    platforms: frozenset[str] | None = None
    unscheduled_all: bool = False
    unscheduled_platforms: frozenset[str] = frozenset()


@dataclass(frozen=True)
class _ItemCtx:
    rel_path: str
    nodeid: str
    named_platforms: Mapping[str, frozenset[str]]
    errors: list[str]
    named_exprs: Mapping[str, ast.expr] = field(default_factory=dict)
    plat_idx: int | None = None
    arity: int = 1


@dataclass(frozen=True)
class DiscoveredTestItem:
    """Static representation of one test function/method discovered via AST."""

    rel_path: str
    nodeid: str
    lineno: int
    marker_names: frozenset[str]
    allowed_st_platforms: frozenset[str] | None
    required_platforms: frozenset[str]
    unscheduled_platforms: frozenset[str] | None


def _const_str(node: ast.expr | None) -> str | None:
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def _is_attr_call(expr: ast.expr, root_id: str, attr_name: str) -> bool:
    return (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Attribute)
        and expr.func.attr == attr_name
        and isinstance(expr.func.value, ast.Name)
        and expr.func.value.id == root_id
    )


def _marker_name_from_func(func: ast.expr) -> str | None:
    if not isinstance(func, ast.Attribute):
        return None
    p = func.value
    if isinstance(p, ast.Name) and p.id == "mark":
        return func.attr
    if (
        isinstance(p, ast.Attribute)
        and p.attr == "mark"
        and isinstance(p.value, ast.Name)
        and p.value.id == "pytest"
    ):
        return func.attr
    return None


def _extract_direct_markers(expr: ast.expr) -> list[_MarkerCall]:
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return [m for elt in expr.elts for m in _extract_direct_markers(elt)]
    if isinstance(expr, ast.IfExp):
        return [*_extract_direct_markers(expr.body), *_extract_direct_markers(expr.orelse)]
    if isinstance(expr, ast.Call) and (name := _marker_name_from_func(expr.func)) is not None:
        return [_MarkerCall(name, tuple(expr.args), tuple(expr.keywords), expr.lineno)]
    if isinstance(expr, ast.Attribute) and (name := _marker_name_from_func(expr)) is not None:
        return [_MarkerCall(name, (), (), expr.lineno)]
    return []


def _pytestmark_assignments(body: Sequence[ast.stmt]) -> list[_MarkerCall]:
    marks: list[_MarkerCall] = []
    for stmt in body:
        if isinstance(stmt, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == "pytestmark" for t in stmt.targets
        ):
            marks.extend(_extract_direct_markers(stmt.value))
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id == "pytestmark"
        ):
            if stmt.value is not None:
                marks.extend(_extract_direct_markers(stmt.value))
    return marks


def _collect_named_platforms(
    body: Sequence[ast.stmt], inherited: Mapping[str, frozenset[str]]
) -> dict[str, frozenset[str]]:
    bindings = dict(inherited)
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            val_node, targets = stmt.value, stmt.targets
        elif isinstance(stmt, ast.AnnAssign):
            val_node, targets = stmt.value, [stmt.target]
        else:
            continue
        if not isinstance(val_node, (ast.List, ast.Tuple, ast.Set)) or not val_node.elts:
            continue
        found: set[str] = set()
        for elt in val_node.elts:
            s = _const_str(elt)
            if s is None and _is_attr_call(elt, "pytest", "param") and isinstance(elt, ast.Call) and elt.args:
                s = _const_str(elt.args[0])
            if s is None or s not in _ALL_ST_PLATFORMS:
                found.clear()
                break
            found.add(s)
        if found:
            for tgt in targets:
                if isinstance(tgt, ast.Name):
                    bindings[tgt.id] = frozenset(found)
    return bindings


def _collect_named_exprs(
    body: Sequence[ast.stmt], inherited: Mapping[str, ast.expr] | None = None
) -> dict[str, ast.expr]:
    bindings = dict(inherited or {})
    for stmt in body:
        if isinstance(stmt, ast.Assign):
            for tgt in stmt.targets:
                if isinstance(tgt, ast.Name):
                    bindings[tgt.id] = stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None and isinstance(stmt.target, ast.Name):
            bindings[stmt.target.id] = stmt.value
    return bindings


def _resolve_platform_arg(
    arg: ast.expr, bindings: Mapping[str, frozenset[str] | None], *, loc: str, errors: list[str]
) -> tuple[set[str] | None, bool]:
    target = arg.value if isinstance(arg, ast.Starred) else arg
    if isinstance(arg, ast.Starred) and isinstance(target, ast.Name) and target.id in _GENERIC_PLATFORM_NAMES:
        onboard = target.id in ("ONBOARD_PLATFORM_IDS", "ONBOARD_PLATFORMS")
        return ({"a2a3", "a5"} if onboard else set(_ALL_ST_PLATFORMS)), False
    if (val := _const_str(target)) is not None:
        if val not in _ALL_ST_PLATFORMS:
            errors.append(f"{loc}: unknown platform(s) {[val]}")
            return set(), True
        return {val}, False
    if isinstance(target, ast.Name) and target.id in bindings:
        bound = bindings[target.id]
        return (None, False) if bound is None else (set(bound), False)
    errors.append(f"{loc}: unresolvable platform expression {ast.unparse(arg)!r}")
    return set(), True


def _validate_ci_unscheduled(mark: _MarkerCall, loc: str, errors: list[str]) -> frozenset[str] | None:
    if any(kw.arg is None for kw in mark.keywords):
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled does not accept **kwargs")
        return frozenset()
    kw_map = {kw.arg: kw.value for kw in mark.keywords if kw.arg is not None}
    bad_keys = bool(set(kw_map) - {"tier", "platforms", "reason", "issue"})
    if bad_keys or len(mark.args) > 1 or ("tier" in kw_map and mark.args):
        errors.append(f"{loc}: invalid @pytest.mark.ci_unscheduled arguments")
        return frozenset()
    tier = _const_str(kw_map.get("tier", mark.args[0] if mark.args else None))
    if tier is None or tier not in _VALID_UNSCHEDULED_TIERS:
        valid = sorted(_VALID_UNSCHEDULED_TIERS)
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled requires tier in {valid}, got {tier!r}")
        return frozenset()
    if not (reason := _const_str(kw_map.get("reason"))) or not reason.strip():
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled requires a non-empty reason=... string")
        return frozenset()
    if "issue" in kw_map and (not (iss := _const_str(kw_map["issue"])) or not iss.strip()):
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled issue=... must be a non-empty string")
        return frozenset()
    if tier == "quarantine" and "issue" not in kw_map:
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled(tier='quarantine') requires a non-empty issue=...")
        return frozenset()
    if (plat_node := kw_map.get("platforms")) is None:
        return None
    raw_elts = [plat_node] if isinstance(plat_node, ast.Constant) else []
    if isinstance(plat_node, (ast.Tuple, ast.List, ast.Set)):
        raw_elts = list(plat_node.elts)
    plat_strs = [_const_str(e) for e in raw_elts]
    if not plat_strs or any(p is None for p in plat_strs):
        errors.append(
            f"{loc}: @pytest.mark.ci_unscheduled platforms=... must contain non-empty string literals"
        )
        return frozenset()
    clean = [p for p in plat_strs if p is not None]
    if bad := [p for p in clean if p not in _ALL_DOMAINS]:
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled unknown platform(s) {bad}")
        return frozenset()
    return frozenset(clean)


def _eval_platforms_mark(
    mark: _MarkerCall, bindings: Mapping[str, frozenset[str] | None], loc: str, errors: list[str]
) -> tuple[set[str] | None, bool]:
    bad_kw = any(kw.arg != "reason" for kw in mark.keywords)
    if bad_kw or not mark.args:
        errors.append(f"{loc}: @pytest.mark.platforms requires positional platforms and optional reason=...")
        return set(), True
    resolved, any_unrestricted, had_err = set[str](), False, False
    for arg in mark.args:
        vals, err = _resolve_platform_arg(arg, bindings, loc=loc, errors=errors)
        had_err = had_err or err
        if vals is None:
            any_unrestricted = True
        else:
            resolved.update(vals)
    return (None if any_unrestricted else resolved), had_err


def _inspect_pytest_param(
    expr: ast.Call, bind_map: Mapping[str, frozenset[str] | None], ctx: _ItemCtx
) -> _ParamRow:
    full_bind: dict[str, frozenset[str] | None] = {**ctx.named_platforms, **bind_map}
    marks_kw = next((kw.value for kw in expr.keywords if kw.arg == "marks"), None)
    marks = _extract_direct_markers(marks_kw) if marks_kw is not None else []
    mark_plat, unsch_all, unsch_plats = None, False, set[str]()
    for mark in marks:
        loc = f"{ctx.rel_path}:{mark.lineno} ({ctx.nodeid})"
        if mark.name == "platforms":
            resolved, had_err = _eval_platforms_mark(mark, full_bind, loc, ctx.errors)
            if resolved is not None and (resolved or had_err):
                mark_plat = resolved if mark_plat is None else (mark_plat & resolved)
        elif mark.name == "ci_unscheduled":
            if (parsed := _validate_ci_unscheduled(mark, loc, ctx.errors)) is None:
                unsch_all = True
            else:
                unsch_plats.update(parsed)
    val_plat: set[str] | None = None
    if ctx.plat_idx is not None and ctx.plat_idx < len(expr.args):
        loc = f"{ctx.rel_path}:{getattr(expr, 'lineno', 1)} ({ctx.nodeid})"
        vals, err = _resolve_platform_arg(expr.args[ctx.plat_idx], full_bind, loc=loc, errors=ctx.errors)
        if vals is not None and (vals or err):
            val_plat = vals
    eff = val_plat if mark_plat is None else (mark_plat if val_plat is None else (mark_plat & val_plat))
    return _ParamRow(frozenset(eff) if eff is not None else None, unsch_all, frozenset(unsch_plats))


def _comp_platform_bindings(
    generators: Sequence[ast.comprehension],
    named_platforms: Mapping[str, frozenset[str]],
    *,
    is_plat_axis: bool,
) -> dict[str, frozenset[str] | None]:
    bindings: dict[str, frozenset[str] | None] = {}
    for gen in generators:
        if isinstance(gen.target, ast.Name) and isinstance(gen.iter, ast.Name):
            it = gen.iter.id
            if it in _GENERIC_PLATFORM_NAMES:
                if is_plat_axis and not gen.ifs:
                    bindings[gen.target.id] = None
                else:
                    onboard = it in ("ONBOARD_PLATFORM_IDS", "ONBOARD_PLATFORMS")
                    bindings[gen.target.id] = frozenset({"a2a3", "a5"}) if onboard else _ALL_ST_PLATFORMS
            elif it in named_platforms:
                bindings[gen.target.id] = named_platforms[it]
    return bindings


def _inspect_param_row(
    expr: ast.expr,
    ctx: _ItemCtx,
    bmap: Mapping[str, frozenset[str] | None],
    seen: frozenset[str] = frozenset(),
) -> list[_ParamRow]:
    if isinstance(expr, ast.Starred):
        return _inspect_dimension_values(expr.value, ctx, bmap, seen)
    if _is_attr_call(expr, "pytest", "param") and isinstance(expr, ast.Call):
        return [_inspect_pytest_param(expr, bmap, ctx)]
    if ctx.plat_idx is not None:
        loc = f"{ctx.rel_path}:{getattr(expr, 'lineno', 1)} ({ctx.nodeid})"
        vnode: ast.expr | None = expr if ctx.arity <= 1 else None
        if ctx.arity > 1 and isinstance(expr, (ast.Tuple, ast.List)) and ctx.plat_idx < len(expr.elts):
            vnode = expr.elts[ctx.plat_idx]
        if vnode is None:
            ctx.errors.append(f"{loc}: unresolvable platform parameter row {ast.unparse(expr)!r}")
            return [_ParamRow(platforms=frozenset())]
        vals, err = _resolve_platform_arg(vnode, bmap, loc=loc, errors=ctx.errors)
        return [_ParamRow(platforms=frozenset(vals) if (vals is not None and (vals or err)) else None)]
    return [_ParamRow()]


_STATIC_SEQ_NODES = (ast.List, ast.Tuple, ast.Set, ast.GeneratorExp, ast.ListComp)


def _inspect_dimension_values(
    expr: ast.expr,
    ctx: _ItemCtx,
    bindings: Mapping[str, frozenset[str] | None] | None = None,
    seen: frozenset[str] = frozenset(),
) -> list[_ParamRow]:
    bmap: dict[str, frozenset[str] | None] = {**ctx.named_platforms, **(bindings or {})}
    loc = f"{ctx.rel_path}:{getattr(expr, 'lineno', 1)} ({ctx.nodeid})"
    if isinstance(expr, ast.Name):
        bound_expr = ctx.named_exprs.get(expr.id) if expr.id not in seen else None
        if bound_expr is not None and (
            isinstance(bound_expr, _STATIC_SEQ_NODES)
            or (isinstance(bound_expr, ast.BinOp) and isinstance(bound_expr.op, ast.Add))
        ):
            return _inspect_dimension_values(bound_expr, ctx, bmap, seen | {expr.id})
        if ctx.plat_idx is None:
            return [_ParamRow()]
        if expr.id in _GENERIC_PLATFORM_NAMES:
            return [_ParamRow(platforms=None)]
        if expr.id in bmap:
            return [_ParamRow(platforms=bmap[expr.id])]
        ctx.errors.append(f"{loc}: unresolvable platform parameter source {expr.id!r}")
        return [_ParamRow(platforms=frozenset())]
    if isinstance(expr, ast.Starred):
        return _inspect_dimension_values(expr.value, ctx, bmap, seen)
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Add):
        left = _inspect_dimension_values(expr.left, ctx, bmap, seen)
        right = _inspect_dimension_values(expr.right, ctx, bmap, seen)
        return [*left, *right]
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        return [row for elt in expr.elts for row in _inspect_param_row(elt, ctx, bmap, seen)]
    if isinstance(expr, (ast.GeneratorExp, ast.ListComp)):
        c_bind = _comp_platform_bindings(
            expr.generators, ctx.named_platforms, is_plat_axis=ctx.plat_idx is not None
        )
        return _inspect_param_row(expr.elt, ctx, {**bmap, **c_bind}, seen)
    return _inspect_param_row(expr, ctx, bmap, seen)


def _merge_plat_axis(rows: list[_ParamRow]) -> list[_ParamRow]:
    kept = [r for r in rows if r.unscheduled_all or r.unscheduled_platforms]
    plain = [r for r in rows if not (r.unscheduled_all or r.unscheduled_platforms)]
    if any(r.platforms is None for r in plain):
        return [*kept, _ParamRow(None)]
    merged = frozenset(p for r in plain if r.platforms for p in r.platforms)
    return [*kept, _ParamRow(merged)] if merged else (kept or rows)


def _extract_param_dimensions(decorators: Sequence[ast.expr], base_ctx: _ItemCtx) -> list[list[_ParamRow]]:
    dimensions: list[list[_ParamRow]] = []
    for dec in decorators:
        target = dec.body if isinstance(dec, ast.IfExp) else dec
        if not isinstance(target, ast.Call):
            continue
        if _is_attr_call(target, "st", "cases"):
            if rows := [r for arg in target.args for r in _inspect_dimension_values(arg, base_ctx)]:
                dimensions.append(list(dict.fromkeys(rows)))
        elif _marker_name_from_func(target.func) == "parametrize":
            kw_map = {kw.arg: kw.value for kw in target.keywords if kw.arg is not None}
            arg0 = target.args[0] if len(target.args) >= 1 else kw_map.get("argnames")
            arg1 = target.args[1] if len(target.args) >= 2 else kw_map.get("argvalues")
            if arg0 is None or arg1 is None:
                continue
            names = [p.strip() for p in s.split(",") if p.strip()] if (s := _const_str(arg0)) else []
            if (
                not names
                and isinstance(arg0, (ast.Tuple, ast.List))
                and all(_const_str(e) for e in arg0.elts)
            ):
                names = [n.strip() for e in arg0.elts if (n := _const_str(e)) and n.strip()]
            is_st_runtime = base_ctx.rel_path.startswith("tests/st/") and not base_ctx.rel_path.startswith(
                "tests/st/codegen/"
            )
            plat_idx = names.index("platform") if (is_st_runtime and "platform" in names) else None
            rows = list(
                dict.fromkeys(
                    _inspect_dimension_values(
                        arg1, replace(base_ctx, plat_idx=plat_idx, arity=max(1, len(names)))
                    )
                )
            )
            if rows:
                dimensions.append(
                    _merge_plat_axis(rows) if (plat_idx is not None and len(rows) > 1) else rows
                )
    return dimensions


def _expand_and_resolve_st(
    base_row: _ParamRow, dimensions: Sequence[Sequence[_ParamRow]]
) -> tuple[frozenset[str] | None, frozenset[str], frozenset[str] | None]:
    combos = [base_row]
    for dim in dimensions:
        next_combos: list[_ParamRow] = []
        for a, r in itertools.product(combos, dim):
            plats = (
                r.platforms
                if a.platforms is None
                else (a.platforms if r.platforms is None else (a.platforms & r.platforms))
            )
            next_combos.append(
                _ParamRow(
                    plats,
                    a.unscheduled_all or r.unscheduled_all,
                    a.unscheduled_platforms | r.unscheduled_platforms,
                )
            )
        combos = next_combos
    any_unrestricted, combined_allowed, req_union, unwaived_req = False, set[str](), set[str](), set[str]()
    for c in combos:
        if c.platforms is not None and not c.platforms:
            continue
        if c.platforms is None:
            any_unrestricted, row_req = True, frozenset({"a2a3"})
        else:
            combined_allowed.update(c.platforms)
            req: set[str] = set()
            if {"a2a3", "a2a3sim"} & c.platforms:
                req.add("a2a3" if "a2a3" in c.platforms else "a2a3sim")
            if {"a5", "a5sim"} & c.platforms:
                req.add("a5" if "a5" in c.platforms else "a5sim")
            row_req = frozenset(req) or c.platforms
        req_union.update(row_req)
        if not c.unscheduled_all:
            unwaived_req.update(row_req - c.unscheduled_platforms)
    allowed = None if any_unrestricted else frozenset(combined_allowed)
    required = frozenset(req_union)
    waived = None if (base_row.unscheduled_all and not unwaived_req) else (required - unwaived_req)
    return allowed, required, waived


def _build_test_item(
    rel_path: str,
    nodeid: str,
    lineno: int,
    marks: Sequence[_MarkerCall],
    decorators: Sequence[ast.expr],
    named_platforms: Mapping[str, frozenset[str]],
    errors: list[str],
    named_exprs: Mapping[str, ast.expr] | None = None,
) -> DiscoveredTestItem:
    ctx = _ItemCtx(rel_path, nodeid, named_platforms, errors, named_exprs=named_exprs or {})
    dimensions = _extract_param_dimensions(decorators, ctx)
    outer_unsch_all, outer_unsch_sub = False, set[str]()
    for mark in marks:
        if mark.name == "ci_unscheduled":
            if (
                parsed := _validate_ci_unscheduled(mark, f"{rel_path}:{mark.lineno} ({nodeid})", errors)
            ) is None:
                outer_unsch_all = True
            else:
                outer_unsch_sub.update(parsed)

    if rel_path.startswith("tests/st/codegen/"):
        plat = "a2a3" if rel_path in _A2A3_CODEGEN_EXCEPTIONS else "codegen"
        allowed = frozenset({"a2a3"}) if plat == "a2a3" else None
        required, waived = frozenset({plat}), (None if outer_unsch_all else frozenset(outer_unsch_sub))
    elif rel_path.startswith("tests/st/"):
        plat_marks = [m for m in marks if m.name == "platforms"]
        outer_allowed: frozenset[str] | None = None
        for m in plat_marks:
            resolved, _ = _eval_platforms_mark(
                m, named_platforms, f"{rel_path}:{m.lineno} ({nodeid})", errors
            )
            if resolved is not None:
                outer_allowed = (
                    frozenset(resolved) if outer_allowed is None else (outer_allowed & frozenset(resolved))
                )
        base = _ParamRow(outer_allowed, outer_unsch_all, frozenset(outer_unsch_sub))
        allowed, required, waived = _expand_and_resolve_st(base, dimensions)
    else:
        allowed, required = None, frozenset({"host"})
        dim_waived = bool(dimensions) and any(
            all(r.unscheduled_all or "host" in r.unscheduled_platforms for r in d) for d in dimensions
        )
        waived = None if (outer_unsch_all or "host" in outer_unsch_sub or dim_waived) else frozenset()
    return DiscoveredTestItem(
        rel_path, nodeid, lineno, frozenset(m.name for m in marks), allowed, required, waived
    )


def _is_disabled_class(node: ast.ClassDef) -> bool:
    for s in node.body:
        if isinstance(s, ast.Assign) and isinstance(s.value, ast.Constant) and s.value.value is False:
            if any(isinstance(t, ast.Name) and t.id == "__test__" for t in s.targets):
                return True
    return False


def discover_test_items(root: Path, errors: list[str]) -> list[DiscoveredTestItem]:
    """Scan all ``test_*.py`` files under ``root / 'tests'`` via AST."""
    tests_root = root / "tests"
    if not tests_root.is_dir():
        return []
    discovered: list[DiscoveredTestItem] = []
    for file_path in sorted(tests_root.rglob("test_*.py")):
        if "__pycache__" in file_path.parts:
            continue
        rel_path = file_path.relative_to(root).as_posix()
        try:
            tree = ast.parse(file_path.read_text(encoding="utf-8"), filename=rel_path)
        except SyntaxError as exc:
            errors.append(
                f"{rel_path}:{exc.lineno or 1}: SyntaxError while scanning test inventory: {exc.msg}"
            )
            continue
        mod_marks = _pytestmark_assignments(tree.body)
        mod_named = _collect_named_platforms(tree.body, _BUILTIN_NAMED_PLATFORMS)
        mod_exprs = _collect_named_exprs(tree.body)
        before = len(discovered)

        def walk(
            body: Sequence[ast.stmt],
            qual: tuple[str, ...],
            marks: Sequence[_MarkerCall],
            decs: Sequence[ast.expr],
            named: Mapping[str, frozenset[str]],
            exprs: Mapping[str, ast.expr],
        ) -> None:
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                    "test_"
                ):
                    fn_marks = [*marks, *(m for d in node.decorator_list for m in _extract_direct_markers(d))]
                    nid = "::".join((rel_path, *qual, node.name))
                    fn_decs = [*decs, *node.decorator_list]
                    discovered.append(
                        _build_test_item(rel_path, nid, node.lineno, fn_marks, fn_decs, named, errors, exprs)
                    )
                elif (
                    isinstance(node, ast.ClassDef)
                    and node.name.startswith("Test")
                    and not _is_disabled_class(node)
                ):
                    dec_marks = [m for d in node.decorator_list for m in _extract_direct_markers(d)]
                    c_marks = [*marks, *_pytestmark_assignments(node.body), *dec_marks]
                    c_named = _collect_named_platforms(node.body, named)
                    c_exprs = _collect_named_exprs(node.body, exprs)
                    walk(
                        node.body,
                        (*qual, node.name),
                        c_marks,
                        [*decs, *node.decorator_list],
                        c_named,
                        c_exprs,
                    )

        walk(tree.body, (), mod_marks, (), mod_named, mod_exprs)
        if len(discovered) == before:
            discovered.append(
                _build_test_item(rel_path, rel_path, 1, mod_marks, (), mod_named, errors, mod_exprs)
            )
    return discovered


def _eval_bool_expr(
    expr_text: str, predicate: Mapping[str, bool] | None = None, *, nodeid_lower: str = ""
) -> bool:
    if not expr_text.strip():
        return True

    def ev(node: ast.AST) -> bool:
        if isinstance(node, ast.BoolOp):
            return (
                all(ev(v) for v in node.values)
                if isinstance(node.op, ast.And)
                else any(ev(v) for v in node.values)
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not ev(node.operand)
        if isinstance(node, ast.Name):
            return (
                bool(predicate.get(node.id, False))
                if predicate is not None
                else (node.id.lower() in nodeid_lower)
            )
        raise ValueError(f"Unsupported expression node in {expr_text!r}: {ast.dump(node)}")

    return ev(ast.parse(expr_text, mode="eval").body)


def _target_matches(target: str, item: DiscoveredTestItem) -> bool:
    clean = target.rstrip("/")
    if "::" in clean:
        return item.nodeid == clean or item.nodeid.startswith(f"{clean}::")
    return item.rel_path == clean or item.rel_path.startswith(f"{clean}/")


def suite_matches_item(suite: SuiteSpec, item: DiscoveredTestItem, platform: str) -> bool:
    """Return True if *suite* collects and runs *item* on *platform*."""
    if platform not in suite.active_platforms:
        return False
    if platform in _ALL_ST_PLATFORMS and item.allowed_st_platforms is not None:
        if platform not in item.allowed_st_platforms:
            return False
    if any(_target_matches(e, item) for e in (*suite.exclude_targets, *suite.deselect_targets)):
        return False
    if not any(_target_matches(t, item) for t in suite.targets):
        return False
    if suite.marker_expr and not _eval_bool_expr(
        suite.marker_expr, predicate={n: True for n in item.marker_names}
    ):
        return False
    return not (
        suite.keyword_expr and not _eval_bool_expr(suite.keyword_expr, nodeid_lower=item.nodeid.lower())
    )


def collect_unscheduled_keys(
    items: Sequence[DiscoveredTestItem], suites: Mapping[str, SuiteSpec]
) -> set[str]:
    """Return all ``nodeid@platform`` keys not covered by any suite or ``ci_unscheduled`` marker."""
    suite_list = list(suites.values())
    return {
        f"{item.nodeid}@{plat}"
        for item in items
        for plat in sorted(item.required_platforms)
        if item.unscheduled_platforms is not None
        and plat not in item.unscheduled_platforms
        and not any(suite_matches_item(s, item, plat) for s in suite_list)
    }


def check_suite_coverage(
    root: Path,
    *,
    suites: Mapping[str, SuiteSpec] = SUITES,
    baseline: frozenset[str] = LEGACY_UNSCHEDULED_BASELINE,
    max_baseline_count: int = MAX_LEGACY_BASELINE_COUNT,
) -> list[str]:
    """Run all static CI suite coverage checks against *root* and return human-readable errors."""
    errors: list[str] = []
    if len(baseline) > max_baseline_count:
        errors.append(
            f"LEGACY_UNSCHEDULED_BASELINE grew to {len(baseline)} entries (max: {max_baseline_count}); "
            "schedule new tests in tests/ci/suites.py or use @pytest.mark.ci_unscheduled"
        )
    items = discover_test_items(root, errors)
    primary_suites = [s for s in suites.values() if not s.is_supplementary]
    for item in items:
        for plat in _ALL_DOMAINS:
            by_tier: dict[str, list[str]] = {}
            for s in primary_suites:
                if suite_matches_item(s, item, plat):
                    by_tier.setdefault(s.tier, []).append(s.name)
            for tier, matched in sorted(by_tier.items()):
                if len(matched) > 1:
                    joined = ", ".join(matched)
                    errors.append(
                        f"{item.nodeid}@{plat}: duplicate scheduling across {tier!r} suites: {joined}"
                    )

    actual = collect_unscheduled_keys(items, suites)
    errors.extend(
        f"{m}: unscheduled test is not covered by any suite in tests/ci/suites.py "
        "(schedule it in a suite or annotate with @pytest.mark.ci_unscheduled)"
        for m in sorted(actual - baseline)
    )
    errors.extend(
        f"{s}: stale entry in LEGACY_UNSCHEDULED_BASELINE (delete it from LEGACY_UNSCHEDULED_BASELINE)"
        for s in sorted(baseline - actual)
    )
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the static CI suite coverage gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=_REPO_ROOT)
    parser.add_argument("--print-unscheduled", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    if args.print_unscheduled:
        parse_errors: list[str] = []
        items = discover_test_items(root, parse_errors)
        for err in parse_errors:
            print(f"ERROR: {err}", file=sys.stderr)
        for key in sorted(collect_unscheduled_keys(items, SUITES)):
            print(key)
        return 1 if parse_errors else 0
    if errors := check_suite_coverage(root):
        for err in errors:
            print(err, file=sys.stderr)
        print(f"\nFound {len(errors)} CI suite coverage violation(s).", file=sys.stderr)
        return 1
    print("CI suite coverage check passed with 0 errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
