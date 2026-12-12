# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Declarative CI test suite registry across PR, Daily, and Opt-In tiers.

Pure Python 3.10+ standard library module so lightweight lint and summary jobs
can inspect the full CI inventory without importing torch, pypto, or pytest.

Note on standalone examples:
    User-facing runnable scripts under ``examples/`` and ``docs/en/user/`` are
    executed by ``tests/docs/run_examples.py`` and ``tests/docs/run_doc_examples.py``
    rather than pytest suites; ``tests/st/examples/`` runs inside ``st-a2a3-shard-a``.
"""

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
    description: str = ""

    def __post_init__(self) -> None:
        if self.tier not in VALID_TIERS:
            raise ValueError(f"Suite {self.name!r}: tier must be in {sorted(VALID_TIERS)}, got {self.tier!r}")
        if self.platform not in VALID_PLATFORMS:
            raise ValueError(
                f"Suite {self.name!r}: platform must be in {sorted(VALID_PLATFORMS)}, got {self.platform!r}"
            )
        if not self.targets:
            raise ValueError(f"Suite {self.name!r}: targets must not be empty")

    @property
    def active_platforms(self) -> tuple[str, ...]:
        """Return individual platform identifiers covered by this suite."""
        return tuple(part.strip() for part in self.platform.split(",") if part.strip())


_SUITE_LIST: tuple[SuiteSpec, ...] = (
    SuiteSpec(
        name="ut-host",
        tier="pr",
        platform="host",
        targets=("tests/ut", "tests/lint"),
        host_workers=32,
        description="Device-free host unit and repository lint tests",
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
        description="PTOAS assembly regression tests under --require-ptoas",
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
        is_supplementary=True,
        description="CPU simulator target admission and PTOAS cast scratch planner checks",
    ),
    SuiteSpec(
        name="st-codegen",
        tier="pr",
        platform="codegen",
        targets=("tests/st/codegen",),
        exclude_targets=("tests/st/codegen/torch/test_torch_codegen_paged_attention.py",),
        codegen_only=True,
        host_workers=16,
        description="Device-free C++ kernel and orchestration codegen tests",
    ),
    SuiteSpec(
        name="st-a2a3-shard-a",
        tier="pr",
        platform="a2a3",
        targets=(
            "tests/st/examples",
            "tests/st/harness",
            "tests/st/runtime",
        ),
        exclude_targets=(
            "tests/st/runtime/ops",
            "tests/st/runtime/cross_core",
            "tests/st/runtime/kernel",
            "tests/st/runtime/vpto",
        ),
        marker_expr="not multi_card",
        precompile_workers=16,
        device_workers=1,
        cards_per_worker=1,
        queue_timeout_sec=3600,
        max_time_sec=1800,
        description="A2/A3 single-card system tests shard A (models, control flow, scheduling, harness)",
    ),
    SuiteSpec(
        name="st-a2a3-shard-b",
        tier="pr",
        platform="a2a3",
        targets=(
            "tests/st/runtime/ops",
            "tests/st/runtime/cross_core",
            "tests/st/runtime/kernel",
            "tests/st/distributed/test_l2_multi_orch.py",
            "tests/st/codegen/torch/test_torch_codegen_paged_attention.py",
        ),
        marker_expr="not multi_card",
        precompile_workers=16,
        device_workers=1,
        cards_per_worker=1,
        requires_torch_npu=True,
        queue_timeout_sec=3600,
        max_time_sec=1800,
        description=(
            "A2/A3 single-card system tests shard B (ops, cross_core, torch_npu kernel, L2 multi-orch)"
        ),
    ),
    SuiteSpec(
        name="st-a2a3-dist",
        tier="pr",
        platform="a2a3",
        targets=("tests/st/distributed",),
        exclude_targets=("tests/st/distributed/test_l2_multi_orch.py",),
        device_workers=2,
        cards_per_worker=2,
        queue_timeout_sec=5400,
        max_time_sec=1800,
        description="A2/A3 multi-card distributed collectives and L3 runtime tests",
    ),
    SuiteSpec(
        name="st-a2a3-multicard",
        tier="pr",
        platform="a2a3",
        targets=(
            "tests/st/examples",
            "tests/st/harness",
            "tests/st/runtime",
        ),
        exclude_targets=("tests/st/runtime/vpto",),
        marker_expr="multi_card",
        device_workers=1,
        cards_per_worker=2,
        queue_timeout_sec=3600,
        max_time_sec=900,
        description="A2/A3 multi-card tests outside tests/st/distributed",
    ),
    SuiteSpec(
        name="st-a5-onboard",
        tier="pr",
        platform="a5",
        targets=(
            "tests/st/runtime/cross_core/test_cross_core.py",
            "tests/st/runtime/cross_core/test_w2_fp4_nz_mx_scale.py",
            "tests/st/runtime/ops/test_matmul.py::test_fp32_matmul_clears_inherited_hf32",
            "tests/st/runtime/ops/test_rsqrt.py::test_a5_rsqrt_precision_ulp",
            "tests/st/runtime/ops/test_gemv_a5.py",
            "tests/st/runtime/ops/test_matmul_fp8_mixed.py",
            "tests/st/runtime/ops/test_matmul_mx.py",
            "tests/st/runtime/ops/test_fp4.py::test_direct_fp4_to_fp8_all_patterns",
            "tests/st/runtime/ops/test_quant_mx.py",
            "tests/st/runtime/ops/test_quantized_matmul_mx.py",
            "tests/st/runtime/vpto",
        ),
        keyword_expr="not vpto or persistent or test_reg_extended_onboard",
        forked=True,
        precompile_workers=16,
        device_workers=4,
        cards_per_worker=1,
        prebuild_hooks=("vpto_reg_extended",),
        extra_env=(
            ("OMP_NUM_THREADS", "1"),
            ("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"),
            ("PYPTO_RUN_VPTO_ONBOARD", "1"),
            ("PYPTO_VPTO_TIMEOUT", "900"),
            ("PYPTO_SKIP_RUNTIME_PIN_CHECK", "0"),
        ),
        queue_timeout_sec=7200,
        max_time_sec=3600,
        description="A5 silicon onboard coverage (cross-core, MX, GEMV, persistent VF, extended registers)",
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
        description="Dual-architecture CPU simulator system tests (a2a3sim and a5sim)",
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
            (
                "tests/st/runtime/control_flow/test_dyn_orch_shape.py::"
                "TestDynOrchShapeOperations::test_dyn_orch_paged_attention"
            ),
        ),
        forked=True,
        host_workers=16,
        description="A5 CPU simulator operator and mixed-model system tests",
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
            (
                "tests/st/runtime/control_flow/test_dyn_orch_shape.py::"
                "TestDynOrchShapeOperations::test_dyn_orch_paged_attention"
            ),
        ),
        keyword_expr=(
            "not (test_tile_row_expand or test_fillpad_zero or test_fillpad_max or test_fillpad_min)"
        ),
        forked=True,
        device_workers=1,
        cards_per_worker=1,
        queue_timeout_sec=3600,
        max_time_sec=3600,
        description="Daily nightly A5 onboard system tests",
    ),
    SuiteSpec(
        name="st-a5-dist-optin",
        tier="opt_in",
        platform="a5",
        targets=("tests/st/distributed/test_l3_urma_async.py",),
        device_workers=1,
        cards_per_worker=2,
        extra_env=(("TORCH_DEVICE_BACKEND_AUTOLOAD", "0"),),
        queue_timeout_sec=3600,
        max_time_sec=1800,
        description="Opt-in 2-card A5 URMA async distributed system tests",
    ),
)

SUITES: dict[str, SuiteSpec] = {spec.name: spec for spec in _SUITE_LIST}


def get_suite(name: str) -> SuiteSpec:
    """Look up a registered :class:`SuiteSpec` by name.

    Args:
        name: Registered suite identifier.

    Returns:
        Matching :class:`SuiteSpec`.

    Raises:
        KeyError: If *name* is not in :data:`SUITES`.
    """
    if name not in SUITES:
        available = ", ".join(sorted(SUITES))
        raise KeyError(f"Unknown CI suite {name!r}; expected one of: {available}")
    return SUITES[name]
