# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Declarative CI test suite registry across PR, Daily, and Opt-In tiers (pure Python 3.10+ stdlib)."""

from dataclasses import dataclass

VALID_TIERS: frozenset[str] = frozenset({"pr", "daily", "opt_in"})
VALID_PLATFORMS: frozenset[str] = frozenset(
    {"host", "codegen", "a2a3", "a5", "a2a3sim", "a5sim", "a2a3sim,a5sim"}
)


@dataclass(frozen=True)
class SuiteSpec:
    """Immutable specification of a CI pytest suite."""

    name: str
    tier: str
    platform: str
    targets: tuple[str, ...]
    exclude_targets: tuple[str, ...] = ()
    deselect_targets: tuple[str, ...] = ()
    marker_expr: str = ""
    keyword_expr: str = ""
    require_ptoas: bool = False
    codegen_only: bool = False
    forked: bool = False
    precompile_workers: int = 0
    device_workers: int = 0
    cards_per_worker: int = 1
    host_workers: int = 0
    requires_torch_npu: bool = False
    prebuild_hooks: tuple[str, ...] = ()
    extra_pytest_args: tuple[str, ...] = ()
    extra_env: tuple[tuple[str, str], ...] = ()
    queue_timeout_sec: int = 3600
    max_time_sec: int = 1800
    is_supplementary: bool = False
    supports_streaming: bool = False

    def __post_init__(self) -> None:
        if self.tier not in VALID_TIERS:
            raise ValueError(f"Suite {self.name!r}: tier must be in {sorted(VALID_TIERS)}, got {self.tier!r}")
        if self.platform not in VALID_PLATFORMS:
            raise ValueError(f"Suite {self.name!r}: invalid platform {self.platform!r}")
        if not self.targets:
            raise ValueError(f"Suite {self.name!r}: targets must not be empty")

    @property
    def active_platforms(self) -> tuple[str, ...]:
        return tuple(part.strip() for part in self.platform.split(",") if part.strip())


_TORCH_INTEROP = "tests/st/runtime/kernel/test_torch_interop.py"
_PAGED_ATTN = "tests/st/codegen/torch/test_torch_codegen_paged_attention.py"
_GRAPH_EXEC = "tests/st/runtime/framework_and_models/test_graph_execution.py"
_JIT_CACHE_XPROC = (
    "tests/st/runtime/framework_and_models/test_jit.py::"
    "TestJITExecution::test_persistent_cache_across_processes"
)
_DYN_PAGED_ATTN = (
    "tests/st/runtime/control_flow/test_dyn_orch_shape.py::"
    "TestDynOrchShapeOperations::test_dyn_orch_paged_attention"
)

_SUITE_LIST: tuple[SuiteSpec, ...] = (
    SuiteSpec(
        name="ut-host",
        tier="pr",
        platform="host",
        targets=("tests/ut", "tests/lint"),
        host_workers=32,
    ),
    SuiteSpec(
        name="ut-ptoas",
        tier="pr",
        platform="host",
        targets=("tests/ut/codegen",),
        marker_expr="ptoas_compile",
        require_ptoas=True,
        host_workers=16,
        is_supplementary=True,
    ),
    SuiteSpec(
        name="ut-ptoas-sim",
        tier="pr",
        platform="host",
        targets=(
            "tests/ut/runtime/test_cpu_sim_target.py",
            "tests/ut/codegen/test_ptoas_planner_views.py",
        ),
        keyword_expr="test_cpu_sim_target or tcvt_",
        require_ptoas=True,
        host_workers=16,
        prebuild_hooks=("verify_sim_toolchain",),
        is_supplementary=True,
    ),
    SuiteSpec(
        name="st-codegen",
        tier="pr",
        platform="codegen",
        targets=("tests/st/codegen",),
        exclude_targets=(_PAGED_ATTN,),
        codegen_only=True,
        host_workers=16,
    ),
    SuiteSpec(
        name="st-a2a3-shard-a",
        supports_streaming=True,
        tier="pr",
        platform="a2a3",
        targets=("tests/st/examples", "tests/st/harness", "tests/st/runtime"),
        exclude_targets=(
            "tests/st/runtime/ops",
            "tests/st/runtime/cross_core",
            "tests/st/runtime/kernel",
            "tests/st/runtime/vpto",
            _GRAPH_EXEC,
        ),
        deselect_targets=(_JIT_CACHE_XPROC,),
        marker_expr="not multi_card",
        precompile_workers=16,
        device_workers=1,
    ),
    SuiteSpec(
        name="st-a2a3-shard-b",
        tier="pr",
        platform="a2a3",
        supports_streaming=True,
        targets=("tests/st/runtime/ops", "tests/st/runtime/cross_core", _PAGED_ATTN),
        marker_expr="not multi_card",
        precompile_workers=16,
        device_workers=1,
    ),
    SuiteSpec(
        name="st-a2a3-isolated",
        tier="pr",
        platform="a2a3",
        targets=(_GRAPH_EXEC, _JIT_CACHE_XPROC, "tests/st/distributed/test_l2_multi_orch.py", _TORCH_INTEROP),
        marker_expr="not multi_card",
        forked=True,
        device_workers=1,
        requires_torch_npu=True,
        extra_env=(("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"),),
    ),
    SuiteSpec(
        name="st-a2a3-torch-npu",
        tier="pr",
        platform="a2a3",
        targets=("tests/st/runtime/kernel",),
        exclude_targets=(_TORCH_INTEROP,),
        marker_expr="not multi_card",
        forked=True,
        device_workers=1,
        requires_torch_npu=True,
        extra_env=(("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"),),
    ),
    SuiteSpec(
        name="st-a2a3-dist",
        supports_streaming=True,
        tier="pr",
        platform="a2a3",
        targets=("tests/st/distributed",),
        exclude_targets=("tests/st/distributed/test_l2_multi_orch.py",),
        precompile_workers=16,
        device_workers=2,
        cards_per_worker=2,
        queue_timeout_sec=5400,
    ),
    SuiteSpec(
        name="st-a2a3-multicard",
        tier="pr",
        platform="a2a3",
        targets=("tests/st/examples", "tests/st/harness", "tests/st/runtime"),
        exclude_targets=("tests/st/runtime/vpto",),
        marker_expr="multi_card",
        device_workers=1,
        cards_per_worker=2,
        max_time_sec=900,
    ),
    SuiteSpec(
        name="st-a5-onboard",
        supports_streaming=True,
        tier="pr",
        platform="a5",
        targets=(
            "tests/st/harness/test_case_pipeline.py::test_compile_mark_and_per_entry_platform_routing",
            "tests/st/runtime/cross_core/test_c2v_epilogue.py",
            "tests/st/runtime/cross_core/test_cross_core.py",
            "tests/st/runtime/cross_core/test_explicit_aiv_lane.py",
            "tests/st/runtime/cross_core/test_intra_block.py",
            "tests/st/runtime/cross_core/test_resident_mat.py",
            "tests/st/runtime/cross_core/test_w2_fp4_nz_mx_scale.py",
            "tests/st/runtime/external_kernel/test_cannbotdsl_runtime.py",
            "tests/st/runtime/kernel/test_torch_capture.py",
            "tests/st/runtime/ops/test_a5_buffer_tokens.py",
            "tests/st/runtime/ops/test_auto_tile_matmul.py",
            "tests/st/runtime/ops/test_bitwise_binary.py",
            "tests/st/runtime/ops/test_c2v_fixpipe.py",
            "tests/st/runtime/ops/test_dequant.py",
            "tests/st/runtime/ops/test_div.py::TestTileDiv::test_a5_integer_dtypes",
            "tests/st/runtime/ops/test_fixpipe_epilogue.py",
            "tests/st/runtime/ops/test_fp4.py",
            "tests/st/runtime/ops/test_fp4_transfer.py",
            "tests/st/runtime/ops/test_gemv_a5.py",
            "tests/st/runtime/ops/test_gemv_mx.py",
            "tests/st/runtime/ops/test_matmul.py::test_fp32_matmul_clears_inherited_hf32",
            "tests/st/runtime/ops/test_matmul.py::test_hf32_rounding_and_fp32_restoration",
            "tests/st/runtime/ops/test_matmul_fp8_mixed.py",
            "tests/st/runtime/ops/test_matmul_mx.py",
            "tests/st/runtime/ops/test_matmul_nz.py",
            "tests/st/runtime/ops/test_matmul_phase.py",
            "tests/st/runtime/ops/test_memref_slots.py",
            "tests/st/runtime/ops/test_mgather.py::TestMgather::test_a5_column_vector_row_indices",
            "tests/st/runtime/ops/test_mgather.py::TestMgather::test_gm_to_mat_elem_accepts_oversized_scratch",
            "tests/st/runtime/ops/test_mscatter.py",
            "tests/st/runtime/ops/test_pipe_barrier.py",
            "tests/st/runtime/ops/test_prelu.py::TestTilePrelu::test_a5_unused_placeholder_tmp",
            "tests/st/runtime/ops/test_prelu.py::TestTilePrelu::test_boundary_physical_shapes",
            "tests/st/runtime/ops/test_quant.py",
            "tests/st/runtime/ops/test_quant_coefficient_control_flow.py",
            "tests/st/runtime/ops/test_quant_mixed_column_prefix.py",
            "tests/st/runtime/ops/test_quant_mx.py",
            "tests/st/runtime/ops/test_quant_mx_extended.py",
            "tests/st/runtime/ops/test_quantized_matmul_mx.py",
            "tests/st/runtime/ops/test_reg_convert_saturation.py",
            "tests/st/runtime/ops/test_reg_squeeze.py",
            "tests/st/runtime/ops/test_reinterpret_view.py::test_fp4_byte_decode_offsets_and_reuse_are_bit_exact",
            "tests/st/runtime/ops/test_reinterpret_view.py::test_packed_fp4_byte_reshape_round_trip",
            "tests/st/runtime/ops/test_row_expand_add.py::TestTensorRowExpandAdd::test_tensor_int8_lowering",
            "tests/st/runtime/ops/test_row_expand_add.py::TestTileRowExpandAdd::test_a5_int8_optional_tmp",
            "tests/st/runtime/ops/test_row_expand_add.py::TestTileRowExpandAdd::test_a5_int8_packed_optional_tmp",
            "tests/st/runtime/ops/test_row_expand_add.py::TestTileRowExpandAdd::test_a5_int8_packed_without_tmp",
            "tests/st/runtime/ops/test_row_expand_add.py::TestTileRowExpandAdd::test_a5_int8_without_tmp",
            "tests/st/runtime/ops/test_row_expand_add.py::TestTileRowExpandAdd::test_a5_packed_optional_tmp",
            "tests/st/runtime/ops/test_row_expand_add.py::TestTileRowExpandAdd::test_a5_packed_optional_tmp_with_combined_tail",
            "tests/st/runtime/ops/test_row_expand_add.py::TestTileRowExpandAdd::test_a5_small_mismatched_tmp_placeholder",
            "tests/st/runtime/ops/test_rsqrt.py::test_a5_rsqrt_precision_ulp",
            "tests/st/runtime/ops/test_select.py::test_int8_selection_on_a5",
            "tests/st/runtime/ops/test_select.py::test_register_select_a5",
            "tests/st/runtime/ops/test_sels.py::TestTileSels::test_a5_integer_scalar_dtypes",
            "tests/st/runtime/ops/test_sels.py::TestTileSels::test_a5_unrestricted_tmp_placeholder",
            "tests/st/runtime/ops/test_sels.py::TestTileSels::test_boundary_physical_shapes",
            "tests/st/runtime/ops/test_sels.py::TestTileSels::test_source_and_mask_width_interactions",
            "tests/st/runtime/ops/test_subs.py::TestTensorSubs::test_tensor_bf16_lowering",
            "tests/st/runtime/ops/test_subs.py::TestTileSubs::test_a5_extra_dtypes",
            "tests/st/runtime/ops/test_trans.py::TestTransposeColumnOperations::test_transpose_slice_assemble",
            "tests/st/runtime/ops/test_tri.py::TestTri::test_a5_only_dtypes",
            "tests/st/runtime/scheduling/test_hbg_scalar_gm_visibility.py",
            "tests/st/runtime/test_auto_sync_strategy.py",
            "tests/st/runtime/test_fused_matmul_scatter.py::test_partitioned_matmul_gm_sync",
            "tests/st/runtime/test_fused_matmul_scatter.py::test_padded_c2v_tail",
            "tests/st/runtime/vpto",
        ),
        keyword_expr="not vpto or ((onboard or persistent) and not build and not compilation)",
        precompile_workers=16,
        device_workers=4,
        extra_env=(
            ("OMP_NUM_THREADS", "1"),
            ("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"),
            ("PYPTO_RUN_VPTO_ONBOARD", "1"),
            ("PYPTO_VPTO_TIMEOUT", "900"),
            ("PYPTO_SKIP_RUNTIME_PIN_CHECK", "0"),
        ),
        queue_timeout_sec=7200,
        max_time_sec=3600,
    ),
    SuiteSpec(
        name="st-sim",
        tier="pr",
        platform="a2a3sim,a5sim",
        targets=(
            "tests/st/runtime/ops/test_fillpad_inplace.py",
            "tests/st/runtime/ops/test_cast_saturation.py",
            "tests/st/runtime/cross_core/test_cross_core.py",
        ),
        forked=True,
        host_workers=16,
    ),
    SuiteSpec(
        name="st-a5sim",
        tier="pr",
        platform="a5sim",
        targets=(
            "tests/st/runtime/ops/test_assemble.py",
            "tests/st/runtime/ops/test_gather.py",
            "tests/st/runtime/ops/test_gatherb.py",
            "tests/st/runtime/ops/test_prelu.py",
            "tests/st/runtime/ops/test_random.py",
            "tests/st/runtime/ops/test_sels.py",
            "tests/st/runtime/ops/test_tri.py",
            "tests/st/runtime/framework_and_models/test_qwen3_decode_scope3_mixed.py",
            _DYN_PAGED_ATTN,
        ),
        forked=True,
        host_workers=16,
    ),
    SuiteSpec(
        name="st-a5-daily",
        tier="daily",
        platform="a5",
        targets=(
            "tests/st/runtime/ops/test_assemble.py",
            "tests/st/runtime/ops/test_gather.py",
            "tests/st/runtime/ops/test_random.py",
            "tests/st/runtime/framework_and_models/test_qwen3_decode_scope3_mixed.py",
            _DYN_PAGED_ATTN,
        ),
        keyword_expr=(
            "not (test_tile_row_expand or test_fillpad_zero or test_fillpad_max or test_fillpad_min)"
        ),
        device_workers=1,
        max_time_sec=3600,
    ),
    SuiteSpec(
        name="st-a5-dist-optin",
        tier="opt_in",
        platform="a5",
        targets=(
            "tests/st/distributed/collectives/test_l3_ccu_bf16_allgather.py",
            "tests/st/distributed/test_l3_deferred_completion.py",
            "tests/st/distributed/test_l3_host_comm_domain.py",
            "tests/st/distributed/test_l3_urma_async.py",
            "tests/st/distributed/test_shared_domain.py",
        ),
        precompile_workers=16,
        device_workers=1,
        cards_per_worker=2,
        extra_env=(("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"),),
    ),
)

SUITES: dict[str, SuiteSpec] = {spec.name: spec for spec in _SUITE_LIST}


def get_suite(name: str) -> SuiteSpec:
    """Look up a registered :class:`SuiteSpec` by name."""
    if name not in SUITES:
        raise KeyError(f"Unknown CI suite {name!r}; expected one of: {', '.join(sorted(SUITES))}")
    return SUITES[name]
