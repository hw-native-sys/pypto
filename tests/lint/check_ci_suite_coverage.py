# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Static closed-world AST gate ensuring every test belongs to a CI suite or explicit omission tier.

Pure Python 3.10+ standard library script executed in pre-commit without importing
torch, pypto, or pytest. Enforces:
1. Valid ``@pytest.mark.ci_unscheduled(...)`` marker syntax across all test files.
2. Zero duplicate scheduling across non-supplementary suites of the same tier.
3. Zero unscheduled orphan tests (every required ``nodeid@platform`` must be covered by
   a registered suite, carry ``@pytest.mark.ci_unscheduled``, or appear in the
   shrinking-only ``LEGACY_UNSCHEDULED_BASELINE``).
4. Monotonically shrinking ``LEGACY_UNSCHEDULED_BASELINE`` (stale entries fail the gate).
"""

import argparse
import ast
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.ci.suites import SUITES, SuiteSpec  # noqa: E402

_ALL_ST_PLATFORMS: frozenset[str] = frozenset({"a2a3", "a5", "a2a3sim", "a5sim"})
_ALL_DOMAINS: tuple[str, ...] = ("host", "codegen", "a2a3", "a5", "a2a3sim", "a5sim")
_VALID_UNSCHEDULED_TIERS: frozenset[str] = frozenset({"daily", "manual", "quarantine"})
_VALID_UNSCHEDULED_PLATFORMS: frozenset[str] = frozenset(_ALL_DOMAINS)
_A2A3_CODEGEN_EXCEPTIONS: frozenset[str] = frozenset(
    {"tests/st/codegen/torch/test_torch_codegen_paged_attention.py"}
)

# Shrinking-only baseline of pre-existing unscheduled items as of Phase 3.1.
# Do NOT add new entries here: schedule new tests in tests/ci/suites.py or annotate
# intentional exclusions with @pytest.mark.ci_unscheduled(tier=..., reason=...).
LEGACY_UNSCHEDULED_BASELINE: frozenset[str] = frozenset(
    {
        "tests/st/distributed/collectives/test_l3_ccu_bf16_allgather.py::test_ccu_bf16_allgather@a5",
        "tests/st/distributed/collectives/test_l3_ccu_bf16_allgather.py::test_ccu_bf16_allgather_mixed_domains@a5",
        "tests/st/distributed/test_l3_deferred_completion.py::test_deferred_completion_a5_cross_rank_correctness@a5",
        "tests/st/distributed/test_l3_host_comm_domain.py::test_host_domain_local_mte@a5",
        "tests/st/distributed/test_l3_host_comm_domain.py::test_host_domain_runtime_file_initialization@a5",
        "tests/st/distributed/test_shared_domain.py::test_shared_domain@a5",
        "tests/st/harness/test_case_pipeline.py::test_compile_mark_and_per_entry_platform_routing@a5",
        "tests/st/runtime/cross_core/test_c2v_epilogue.py::test_explicit_c2v_epilogue@a5",
        "tests/st/runtime/cross_core/test_c2v_epilogue.py::test_quantized_fifo_epilogue@a5",
        "tests/st/runtime/cross_core/test_explicit_aiv_lane.py::test_explicit_aiv_lane@a5",
        "tests/st/runtime/cross_core/test_intra_block.py::test_intra_block_payload_reuse@a5",
        "tests/st/runtime/cross_core/test_intra_block.py::test_intra_block_single_aiv@a5",
        "tests/st/runtime/cross_core/test_resident_mat.py::test_aiv_updates_resident_mat@a5",
        "tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py::test_cannbotdsl_compute@a5",
        "tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py::test_cannbotdsl_graph_cache_hit_replay_checks_standalone_bf16_view@a5",
        "tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py::test_cannbotdsl_graph_checks_derived_bf16_view@a5",
        "tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py::test_cannbotdsl_graph_producer_consumer_chain_rebinds@a5",
        "tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py::test_cannbotdsl_graph_rebinds_native_operands@a5",
        "tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py::test_cannbotdsl_jit_compute_chain@a5",
        "tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py::test_cannbotdsl_jit_constexpr_layout@a5",
        "tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py::test_cannbotdsl_runtime_chain@a5",
        "tests/st/runtime/kernel/test_torch_capture.py::test_torch_capture_execution@a5",
        "tests/st/runtime/ops/test_a5_buffer_tokens.py::test_l1_staging_slot_reuse@a5",
        "tests/st/runtime/ops/test_a5_buffer_tokens.py::test_matrix_fix_slot_reuse@a5",
        "tests/st/runtime/ops/test_a5_buffer_tokens.py::test_vector_slot_reuse@a5",
        "tests/st/runtime/ops/test_auto_tile_matmul.py::test_matmul_bias_m_only_bias_resident@a5",
        "tests/st/runtime/ops/test_auto_tile_matmul.py::test_matmul_bias_mn_boundaries@a5",
        "tests/st/runtime/ops/test_auto_tile_matmul.py::test_matmul_bias_mn_k_direct_store@a5",
        "tests/st/runtime/ops/test_auto_tile_matmul.py::test_matmul_bias_mn_k_mat_scratch@a5",
        "tests/st/runtime/ops/test_auto_tile_matmul.py::test_matmul_bias_nondivisor_k_tail@a5",
        "tests/st/runtime/ops/test_bitwise_binary.py::TestBitwiseBinaryFamily::test_bitwise_binary_a5@a5",
        "tests/st/runtime/ops/test_c2v_fixpipe.py::test_non_square_c2v@a5",
        "tests/st/runtime/ops/test_dequant.py::test_dequantization@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_a5_assemble_scaled@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_a5_assemble_scaled_float8@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_acc_to_mat_scaled_relu@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_assemble_last_uint16_nz_byte_block@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_assemble_scaled_integer@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_batched_scaled_store@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_constant_scaled_assemble@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_fixpipe_vector_extract@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_packed_constant_move@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_phased_mat_writebacks@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_quantized_atomic_stores@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_quantized_conv_store@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_runtime_fp32_store@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_runtime_int32_store@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_runtime_scaled_assemble@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_runtime_scaled_move@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_scaled_assemble_before_tail_store@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_scaled_extract_window@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_scaled_move_fp32_acc_to_int8@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_scaled_move_int32_acc_to_bf16@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_unboxed_mat_writebacks@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_vector_scale_fixpipe@a5",
        "tests/st/runtime/ops/test_fixpipe_epilogue.py::test_vector_scale_gm@a5",
        "tests/st/runtime/ops/test_fp4.py::test_fp4_cast_runtime@a5",
        "tests/st/runtime/ops/test_fp4.py::test_fp4_copy_runtime@a5",
        "tests/st/runtime/ops/test_fp4.py::test_packed_fp4_dense_dn_runtime@a5",
        "tests/st/runtime/ops/test_fp4.py::test_packed_fp4_dense_dn_tensor_runtime@a5",
        "tests/st/runtime/ops/test_fp4.py::test_packed_fp4_raw_carrier_runtime@a5",
        "tests/st/runtime/ops/test_fp4.py::test_unaligned_fp4_window_decode@a5",
        "tests/st/runtime/ops/test_fp4_transfer.py::test_packed_fp4_byte_alias_windows@a5",
        "tests/st/runtime/ops/test_fp4_transfer.py::test_packed_fp4_carrier_transfers@a5",
        "tests/st/runtime/ops/test_fp4_transfer.py::test_packed_fp4_fillpad_carriers@a5",
        "tests/st/runtime/ops/test_gemv_mx.py::test_gemv_mx_phased_and_biased@a5",
        "tests/st/runtime/ops/test_gemv_mx.py::test_matmul_mx_phased_and_biased@a5",
        "tests/st/runtime/ops/test_matmul.py::test_hf32_rounding_and_fp32_restoration@a5",
        "tests/st/runtime/ops/test_matmul_nz.py::test_matmul_nz_store@a5",
        "tests/st/runtime/ops/test_matmul_nz.py::test_quantized_nz_channels@a5",
        "tests/st/runtime/ops/test_matmul_nz.py::test_quantized_nz_scalar@a5",
        "tests/st/runtime/ops/test_matmul_nz.py::test_tstore_dynamic_acc_nz_window@a5",
        "tests/st/runtime/ops/test_matmul_nz.py::test_tstore_dynamic_nz_window@a5",
        "tests/st/runtime/ops/test_matmul_nz.py::test_tstore_matrix_windows@a5",
        "tests/st/runtime/ops/test_matmul_phase.py::test_quantized_partial_stores@a5",
        "tests/st/runtime/ops/test_memref_slots.py::test_slots_rotate_at_runtime@a5",
        "tests/st/runtime/ops/test_mgather.py::TestMgather::test_a5_column_vector_row_indices@a5",
        "tests/st/runtime/ops/test_mgather.py::TestMgather::test_gm_to_mat_elem_accepts_oversized_scratch@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterFP16_8x32::test_random_permutation@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterFP16_8x32::test_sequential@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterFP32_8x32::test_random_permutation@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterFP32_8x32::test_reversed@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterFP32_8x32::test_sequential@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterFP32_8x32::test_strided@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterINT32_8x32::test_reversed@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterINT32_8x32::test_sequential@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterLargeShape::test_fp16_random_permutation@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterLargeShape::test_fp32_random_permutation@a5",
        "tests/st/runtime/ops/test_mscatter.py::TestMscatterLargeShape::test_fp32_sequential@a5",
        "tests/st/runtime/ops/test_pipe_barrier.py::test_all_barrier_orders_load_compute_store_on_device@a5",
        "tests/st/runtime/ops/test_pipe_barrier.py::test_cube_pinned_barrier_stays_off_the_vector_kernel@a5",
        "tests/st/runtime/ops/test_pipe_barrier.py::test_mte_barriers_order_load_compute_store_on_device@a5",
        "tests/st/runtime/ops/test_prelu.py::TestTilePrelu::test_a5_unused_placeholder_tmp@a5",
        "tests/st/runtime/ops/test_prelu.py::TestTilePrelu::test_boundary_physical_shapes@a5",
        "tests/st/runtime/ops/test_quant.py::test_quant@a5",
        "tests/st/runtime/ops/test_quant_coefficient_control_flow.py::test_quant_coefficient_nested_window_through_control_flow@a5",
        "tests/st/runtime/ops/test_quant_coefficient_control_flow.py::test_row_quant_coefficient_control_flow@a5",
        "tests/st/runtime/ops/test_quant_mixed_column_prefix.py::test_ordinary_column_prefix_preserves_valid_rows@a5",
        "tests/st/runtime/ops/test_quant_mx_extended.py::test_canonical_axis1_quantization@a5",
        "tests/st/runtime/ops/test_quant_mx_extended.py::test_e5m2_quantization@a5",
        "tests/st/runtime/ops/test_quant_mx_extended.py::test_tensor_e5m2_quantization@a5",
        "tests/st/runtime/ops/test_reg_convert_saturation.py::test_bf16_to_fp16_tile_cast_restores_ctrl60_after_reg_convert@a5",
        "tests/st/runtime/ops/test_reg_convert_saturation.py::test_mixed_reg_convert_and_bf16_to_fp16_tile_cast_in_same_kernel@a5",
        "tests/st/runtime/ops/test_reg_convert_saturation.py::test_reg_convert_fp32_to_bf16_clears_inherited_ctrl@a5",
        "tests/st/runtime/ops/test_reg_convert_saturation.py::test_reg_convert_fp32_to_fp16_clears_inherited_ctrl@a5",
        "tests/st/runtime/ops/test_reg_convert_saturation.py::test_reg_convert_fp32_to_fp8_clears_inherited_ctrl@a5",
        "tests/st/runtime/ops/test_reg_convert_saturation.py::test_reg_convert_fp32_to_int32_clears_inherited_ctrl@a5",
        "tests/st/runtime/ops/test_reg_convert_saturation.py::test_reg_convert_source_mask_zeros_inactive_lanes@a5",
        "tests/st/runtime/ops/test_reg_squeeze.py::test_squeeze@a5",
        "tests/st/runtime/ops/test_reinterpret_view.py::test_fp4_byte_decode_offsets_and_reuse_are_bit_exact@a5",
        "tests/st/runtime/ops/test_reinterpret_view.py::test_packed_fp4_byte_reshape_round_trip@a5",
        "tests/st/runtime/ops/test_select.py::test_int8_selection_on_a5@a5",
        "tests/st/runtime/ops/test_sels.py::TestTileSels::test_a5_unrestricted_tmp_placeholder@a5",
        "tests/st/runtime/ops/test_sels.py::TestTileSels::test_boundary_physical_shapes@a5",
        "tests/st/runtime/ops/test_trans.py::TestTransposeColumnOperations::test_transpose_slice_assemble@a5",
        "tests/st/runtime/ops/test_tri.py::TestTri::test_a5_only_dtypes@a5",
        "tests/st/runtime/scheduling/test_hbg_scalar_gm_visibility.py::test_scalar_read_after_mte_publication@a5",
        "tests/st/runtime/test_auto_sync_strategy.py::test_tagged_loop_reuse_on_a5@a5",
        "tests/st/runtime/test_fused_matmul_scatter.py::test_padded_c2v_tail@a5",
        "tests/st/runtime/test_fused_matmul_scatter.py::test_partitioned_matmul_gm_sync@a5",
        "tests/st/runtime/vpto/test_alias_helper_sync.py::test_complex_masked_alias_compilation@a5",
        "tests/st/runtime/vpto/test_mixed_reg_onboard.py::test_fifo_vf_ring_wrap_onboard@a5",
        "tests/st/runtime/vpto/test_reg_interleave_onboard.py::test_reg_interleave_onboard@a5",
        "tests/st/runtime/vpto/test_simt_atomic_edges_onboard.py::test_simt_atomic_edges@a5",
        "tests/st/runtime/vpto/test_simt_atomic_regressions_onboard.py::test_simt_atomic_regressions@a5",
        "tests/st/runtime/vpto/test_simt_atomics_onboard.py::test_simt_atomics@a5",
        "tests/st/runtime/vpto/test_simt_collectives_onboard.py::test_simt_collectives@a5",
        "tests/st/runtime/vpto/test_simt_collectives_onboard.py::test_simt_compaction@a5",
        "tests/st/runtime/vpto/test_simt_gm_copy_onboard.py::test_simt_gm_copy@a5",
        "tests/st/runtime/vpto/test_simt_interface_gaps_onboard.py::test_simt_interface_gaps@a5",
        "tests/st/runtime/vpto/test_simt_ir_onboard.py::test_simt_integration@a5",
        "tests/st/runtime/vpto/test_simt_ir_onboard.py::test_simt_ir@a5",
        "tests/st/runtime/vpto/test_simt_ir_onboard.py::test_simt_strided@a5",
        "tests/st/runtime/vpto/test_simt_math_onboard.py::test_simt_math@a5",
        "tests/st/runtime/vpto/test_vpto_vf_onboard.py::test_production_build_cache_relocation@a5",
    }
)


@dataclass(frozen=True)
class _MarkerCall:
    name: str
    args: tuple[ast.expr, ...]
    keywords: tuple[ast.keyword, ...]
    lineno: int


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


def _marker_name_from_func(func: ast.expr) -> str | None:
    """Return marker name if *func* looks like ``pytest.mark.<name>`` or ``mark.<name>``."""
    if isinstance(func, ast.Attribute):
        parent = func.value
        if isinstance(parent, ast.Attribute) and parent.attr == "mark":
            if isinstance(parent.value, ast.Name) and parent.value.id == "pytest":
                return func.attr
        if isinstance(parent, ast.Name) and parent.id == "mark":
            return func.attr
    return None


def _extract_direct_markers(expr: ast.expr) -> list[_MarkerCall]:
    """Extract direct marker applications from a decorator or ``pytestmark`` value."""
    if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
        out: list[_MarkerCall] = []
        for elt in expr.elts:
            out.extend(_extract_direct_markers(elt))
        return out
    if isinstance(expr, ast.IfExp):
        return [*_extract_direct_markers(expr.body), *_extract_direct_markers(expr.orelse)]
    if isinstance(expr, ast.Call):
        name = _marker_name_from_func(expr.func)
        if name is not None:
            return [
                _MarkerCall(
                    name=name, args=tuple(expr.args), keywords=tuple(expr.keywords), lineno=expr.lineno
                )
            ]
    if isinstance(expr, ast.Attribute):
        name = _marker_name_from_func(expr)
        if name is not None:
            return [_MarkerCall(name=name, args=(), keywords=(), lineno=expr.lineno)]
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
            and stmt.value is not None
        ):
            marks.extend(_extract_direct_markers(stmt.value))
    return marks


def _is_disabled_test_class(cls_node: ast.ClassDef) -> bool:
    for stmt in cls_node.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if (
                    isinstance(target, ast.Name)
                    and target.id == "__test__"
                    and isinstance(stmt.value, ast.Constant)
                    and stmt.value.value is False
                ):
                    return True
    return False


def _resolve_platform_arg(arg: ast.expr, comp_bindings: Mapping[str, frozenset[str]]) -> set[str]:
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return {arg.value}
    if isinstance(arg, ast.Name) and arg.id in comp_bindings:
        return set(comp_bindings[arg.id])
    return set()


def _comp_platform_bindings(generators: Sequence[ast.comprehension]) -> dict[str, frozenset[str]]:
    bindings: dict[str, frozenset[str]] = {}
    for gen in generators:
        if isinstance(gen.target, ast.Name) and isinstance(gen.iter, ast.Name):
            if gen.iter.id == "ONBOARD_PLATFORM_IDS":
                bindings[gen.target.id] = frozenset({"a2a3", "a5"})
            elif gen.iter.id == "ALL_PLATFORM_IDS":
                bindings[gen.target.id] = _ALL_ST_PLATFORMS
    return bindings


def _extract_param_platform_sets(
    decorators: Sequence[ast.expr],
) -> tuple[list[set[str] | None], list[_MarkerCall]]:
    """Inspect ``@st.cases(...)`` and ``@pytest.mark.parametrize(...)`` for ``pytest.param`` marks."""
    param_plat_sets: list[set[str] | None] = []
    extra_unscheduled: list[_MarkerCall] = []

    def inspect_param_expr(expr: ast.expr, bindings: Mapping[str, frozenset[str]]) -> None:
        if isinstance(expr, ast.Starred):
            inspect_param_expr(expr.value, bindings)
            return
        if isinstance(expr, (ast.List, ast.Tuple)):
            for elt in expr.elts:
                inspect_param_expr(elt, bindings)
            return
        if isinstance(expr, ast.GeneratorExp):
            merged_bindings = {**bindings, **_comp_platform_bindings(expr.generators)}
            inspect_param_expr(expr.elt, merged_bindings)
            return
        if isinstance(expr, ast.Call):
            is_pytest_param = (
                isinstance(expr.func, ast.Attribute)
                and expr.func.attr == "param"
                and isinstance(expr.func.value, ast.Name)
                and expr.func.value.id == "pytest"
            )
            if is_pytest_param:
                marks_kw = next((kw.value for kw in expr.keywords if kw.arg == "marks"), None)
                marks = _extract_direct_markers(marks_kw) if marks_kw is not None else []
                plat_set: set[str] | None = None
                for mark in marks:
                    if mark.name == "platforms":
                        resolved = set[str]()
                        for arg in mark.args:
                            resolved.update(_resolve_platform_arg(arg, bindings))
                        if resolved:
                            plat_set = resolved if plat_set is None else (plat_set & resolved)
                    elif mark.name == "ci_unscheduled":
                        extra_unscheduled.append(mark)
                param_plat_sets.append(plat_set)
                return
        param_plat_sets.append(None)

    for dec in decorators:
        target = dec.body if isinstance(dec, ast.IfExp) else dec
        if not isinstance(target, ast.Call):
            continue
        is_st_cases = (
            isinstance(target.func, ast.Attribute)
            and target.func.attr == "cases"
            and isinstance(target.func.value, ast.Name)
            and target.func.value.id == "st"
        )
        is_parametrize = _marker_name_from_func(target.func) == "parametrize"
        if is_st_cases:
            for arg in target.args:
                inspect_param_expr(arg, {})
        elif is_parametrize and len(target.args) >= 2:
            inspect_param_expr(target.args[1], {})

    return param_plat_sets, extra_unscheduled


def _const_str(node: ast.expr | None) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def _validate_ci_unscheduled(mark: _MarkerCall, loc: str, errors: list[str]) -> frozenset[str] | None:
    """Validate one ``@pytest.mark.ci_unscheduled(...)`` AST node; return covered platforms."""
    kw_map: dict[str, ast.expr] = {}
    for kw in mark.keywords:
        if kw.arg is None:
            errors.append(f"{loc}: @pytest.mark.ci_unscheduled does not accept **kwargs")
            return frozenset()
        kw_map[kw.arg] = kw.value

    unknown = set(kw_map) - {"tier", "platforms", "reason", "issue"}
    if unknown or len(mark.args) > 1 or ("tier" in kw_map and mark.args):
        errors.append(f"{loc}: invalid @pytest.mark.ci_unscheduled arguments")
        return frozenset()

    tier_node = kw_map.get("tier", mark.args[0] if mark.args else None)
    tier = _const_str(tier_node)
    if tier is None or tier not in _VALID_UNSCHEDULED_TIERS:
        valid_tiers = sorted(_VALID_UNSCHEDULED_TIERS)
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled requires tier in {valid_tiers}, got {tier!r}")
        return frozenset()

    reason = _const_str(kw_map.get("reason"))
    if reason is None or not reason.strip():
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled requires a non-empty reason=... string")
        return frozenset()

    if "issue" in kw_map:
        issue_val = _const_str(kw_map["issue"])
        if issue_val is None or not issue_val.strip():
            errors.append(f"{loc}: @pytest.mark.ci_unscheduled issue=... must be a non-empty string")
            return frozenset()
    elif tier == "quarantine":
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled(tier='quarantine') requires a non-empty issue=...")
        return frozenset()

    if "platforms" not in kw_map:
        return None

    plat_node = kw_map["platforms"]
    single = _const_str(plat_node)
    if single is not None:
        plat_strs = [single]
    elif isinstance(plat_node, (ast.Tuple, ast.List, ast.Set)):
        extracted = [_const_str(elt) for elt in plat_node.elts]
        if not extracted or any(item is None for item in extracted):
            errors.append(
                f"{loc}: @pytest.mark.ci_unscheduled platforms=... must contain non-empty string literals"
            )
            return frozenset()
        plat_strs = [item for item in extracted if item is not None]
    else:
        errors.append(
            f"{loc}: @pytest.mark.ci_unscheduled platforms=... must be a string or tuple/list of strings"
        )
        return frozenset()

    bad = [p for p in plat_strs if p not in _VALID_UNSCHEDULED_PLATFORMS]
    if bad:
        errors.append(f"{loc}: @pytest.mark.ci_unscheduled unknown platform(s) {bad}")
        return frozenset()
    return frozenset(plat_strs)


def _derive_required_st_platforms(allowed: frozenset[str] | None) -> frozenset[str]:
    """Map an ST item's allowed platforms to canonical CI required platforms."""
    if allowed is None:
        return frozenset({"a2a3"})
    req: set[str] = set()
    if "a2a3" in allowed:
        req.add("a2a3")
    elif "a2a3sim" in allowed:
        req.add("a2a3sim")
    if "a5" in allowed:
        req.add("a5")
    elif "a5sim" in allowed:
        req.add("a5sim")
    return frozenset(req) or frozenset(allowed)


def _resolve_st_item_platforms(
    rel_path: str,
    nodeid: str,
    marks: Sequence[_MarkerCall],
    param_plat_sets: Sequence[set[str] | None],
    errors: list[str],
) -> tuple[frozenset[str] | None, frozenset[str]]:
    outer_plat_marks = [m for m in marks if m.name == "platforms"]
    outer_allowed: set[str] | None = None
    if outer_plat_marks:
        outer_allowed = set(_ALL_ST_PLATFORMS)
        for mark in outer_plat_marks:
            vals = {a.value for a in mark.args if isinstance(a, ast.Constant) and isinstance(a.value, str)}
            bad = vals - _ALL_ST_PLATFORMS
            if bad:
                errors.append(f"{rel_path}:{mark.lineno} ({nodeid}): unknown platform(s) {sorted(bad)}")
            if vals:
                outer_allowed &= vals

    if not any(p is not None for p in param_plat_sets):
        allowed_frozen = frozenset(outer_allowed) if outer_allowed is not None else None
        return allowed_frozen, _derive_required_st_platforms(allowed_frozen)

    base = outer_allowed if outer_allowed is not None else set(_ALL_ST_PLATFORMS)
    combined_allowed: set[str] = set()
    req_union: set[str] = set()
    for pset in param_plat_sets:
        if pset is None:
            eff = frozenset(outer_allowed) if outer_allowed is not None else None
            combined_allowed.update(outer_allowed if outer_allowed is not None else _ALL_ST_PLATFORMS)
            req_union.update(_derive_required_st_platforms(eff))
        else:
            inter = frozenset(base & pset)
            combined_allowed.update(inter)
            req_union.update(_derive_required_st_platforms(inter))
    return frozenset(combined_allowed), frozenset(req_union)


def _build_test_item(
    rel_path: str,
    nodeid: str,
    lineno: int,
    marks: Sequence[_MarkerCall],
    decorators: Sequence[ast.expr],
    errors: list[str],
) -> DiscoveredTestItem:
    marker_names = frozenset(m.name for m in marks)
    param_plat_sets, param_unscheduled = _extract_param_platform_sets(decorators)

    unscheduled_all = False
    unscheduled_subset: set[str] = set()
    for mark in (*marks, *param_unscheduled):
        if mark.name == "ci_unscheduled":
            parsed = _validate_ci_unscheduled(mark, f"{rel_path}:{mark.lineno} ({nodeid})", errors)
            if parsed is None:
                unscheduled_all = True
            else:
                unscheduled_subset.update(parsed)

    unscheduled_platforms: frozenset[str] | None = None if unscheduled_all else frozenset(unscheduled_subset)

    if rel_path.startswith("tests/st/codegen/"):
        default_plat = "a2a3" if rel_path in _A2A3_CODEGEN_EXCEPTIONS else "codegen"
        allowed = frozenset({"a2a3"}) if default_plat == "a2a3" else None
        required = frozenset({default_plat})
    elif rel_path.startswith("tests/st/"):
        allowed, required = _resolve_st_item_platforms(rel_path, nodeid, marks, param_plat_sets, errors)
    else:
        allowed, required = None, frozenset({"host"})

    return DiscoveredTestItem(
        rel_path=rel_path,
        nodeid=nodeid,
        lineno=lineno,
        marker_names=marker_names,
        allowed_st_platforms=allowed,
        required_platforms=required,
        unscheduled_platforms=unscheduled_platforms,
    )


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
        file_items_before = len(discovered)

        def walk_scope(
            body: Sequence[ast.stmt],
            qual_prefix: tuple[str, ...],
            inherited_marks: Sequence[_MarkerCall],
            inherited_decorators: Sequence[ast.expr],
        ) -> None:
            for node in body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                    "test_"
                ):
                    fn_marks = [*inherited_marks]
                    for dec in node.decorator_list:
                        fn_marks.extend(_extract_direct_markers(dec))
                    nodeid = "::".join((rel_path, *qual_prefix, node.name))
                    discovered.append(
                        _build_test_item(
                            rel_path,
                            nodeid,
                            node.lineno,
                            fn_marks,
                            [*inherited_decorators, *node.decorator_list],
                            errors,
                        )
                    )
                elif isinstance(node, ast.ClassDef) and node.name.startswith("Test"):
                    if _is_disabled_test_class(node):
                        continue
                    cls_marks = [*inherited_marks, *_pytestmark_assignments(node.body)]
                    for dec in node.decorator_list:
                        cls_marks.extend(_extract_direct_markers(dec))
                    walk_scope(
                        node.body,
                        (*qual_prefix, node.name),
                        cls_marks,
                        [*inherited_decorators, *node.decorator_list],
                    )

        walk_scope(tree.body, (), mod_marks, ())
        if len(discovered) == file_items_before:
            discovered.append(_build_test_item(rel_path, rel_path, 1, mod_marks, (), errors))

    return discovered


def _eval_bool_expr(
    expr_text: str, predicate: Mapping[str, bool] | None = None, *, nodeid_lower: str = ""
) -> bool:
    """Evaluate a pytest ``-m`` or ``-k`` boolean expression using ``ast.parse``."""
    if not expr_text.strip():
        return True
    parsed = ast.parse(expr_text, mode="eval").body

    def eval_node(node: ast.AST) -> bool:
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                return all(eval_node(v) for v in node.values)
            return any(eval_node(v) for v in node.values)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return not eval_node(node.operand)
        if isinstance(node, ast.Name):
            if predicate is not None:
                return bool(predicate.get(node.id, False))
            return node.id.lower() in nodeid_lower
        raise ValueError(f"Unsupported expression node in {expr_text!r}: {ast.dump(node)}")

    return eval_node(parsed)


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
    if any(_target_matches(excl, item) for excl in suite.exclude_targets):
        return False
    if not any(_target_matches(tgt, item) for tgt in suite.targets):
        return False
    if suite.marker_expr:
        marker_map = {name: True for name in item.marker_names}
        if not _eval_bool_expr(suite.marker_expr, predicate=marker_map):
            return False
    if suite.keyword_expr:
        if not _eval_bool_expr(suite.keyword_expr, nodeid_lower=item.nodeid.lower()):
            return False
    return True


def collect_unscheduled_keys(
    items: Sequence[DiscoveredTestItem],
    suites: Mapping[str, SuiteSpec],
) -> set[str]:
    """Return all ``nodeid@platform`` keys not covered by any suite or ``ci_unscheduled`` marker."""
    suite_list = list(suites.values())
    unscheduled: set[str] = set()
    for item in items:
        for plat in sorted(item.required_platforms):
            if item.unscheduled_platforms is None or plat in item.unscheduled_platforms:
                continue
            if any(suite_matches_item(suite, item, plat) for suite in suite_list):
                continue
            unscheduled.add(f"{item.nodeid}@{plat}")
    return unscheduled


def check_suite_coverage(
    root: Path,
    *,
    suites: Mapping[str, SuiteSpec] = SUITES,
    baseline: frozenset[str] = LEGACY_UNSCHEDULED_BASELINE,
) -> list[str]:
    """Run all static CI suite coverage checks against *root* and return human-readable errors."""
    errors: list[str] = []
    items = discover_test_items(root, errors)
    primary_suites = [s for s in suites.values() if not s.is_supplementary]

    for item in items:
        for plat in _ALL_DOMAINS:
            by_tier: dict[str, list[str]] = {}
            for suite in primary_suites:
                if suite_matches_item(suite, item, plat):
                    by_tier.setdefault(suite.tier, []).append(suite.name)
            for tier, matched in sorted(by_tier.items()):
                if len(matched) > 1:
                    joined = ", ".join(matched)
                    errors.append(
                        f"{item.nodeid}@{plat}: duplicate scheduling across {tier!r} suites: {joined}"
                    )

    actual_unscheduled = collect_unscheduled_keys(items, suites)
    for missing in sorted(actual_unscheduled - baseline):
        errors.append(
            f"{missing}: unscheduled test is not covered by any suite in tests/ci/suites.py "
            "(schedule it in a suite or annotate with @pytest.mark.ci_unscheduled)"
        )
    for stale in sorted(baseline - actual_unscheduled):
        errors.append(
            f"{stale}: stale entry in LEGACY_UNSCHEDULED_BASELINE "
            "(test is now scheduled, marked @pytest.mark.ci_unscheduled, or removed; "
            "delete it from LEGACY_UNSCHEDULED_BASELINE)"
        )
    return errors


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for the static CI suite coverage gate."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=_REPO_ROOT, help="Repository root path")
    parser.add_argument(
        "--print-unscheduled",
        action="store_true",
        help="Print currently unscheduled nodeid@platform keys and exit 0",
    )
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

    errors = check_suite_coverage(root)
    if errors:
        for err in errors:
            print(err, file=sys.stderr)
        print(f"\nFound {len(errors)} CI suite coverage violation(s).", file=sys.stderr)
        return 1

    print("CI suite coverage check passed with 0 errors.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
