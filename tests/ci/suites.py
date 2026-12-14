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
from typing import Any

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


def _s(
    name: str, tier: str, platform: str, targets: str, *, exclude: str = "", deselect: str = "", **kw: Any
) -> SuiteSpec:
    return SuiteSpec(
        name,
        tier,
        platform,
        tuple(targets.split()),
        exclude_targets=tuple(exclude.split()),
        deselect_targets=tuple(deselect.split()),
        **kw,
    )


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
_A5_ONBOARD_TARGETS = """
    tests/st/runtime/cross_core/test_cross_core.py
    tests/st/runtime/cross_core/test_w2_fp4_nz_mx_scale.py
    tests/st/runtime/ops/test_matmul.py::test_fp32_matmul_clears_inherited_hf32
    tests/st/runtime/ops/test_rsqrt.py::test_a5_rsqrt_precision_ulp
    tests/st/runtime/ops/test_gemv_a5.py
    tests/st/runtime/ops/test_matmul_fp8_mixed.py
    tests/st/runtime/ops/test_matmul_mx.py
    tests/st/runtime/ops/test_fp4.py::test_direct_fp4_to_fp8_all_patterns
    tests/st/runtime/ops/test_select.py::test_register_select_a5
    tests/st/runtime/ops/test_quant_mx.py
    tests/st/runtime/ops/test_quantized_matmul_mx.py
    tests/st/runtime/vpto
"""
_A5_ONBOARD_ENV = tuple(
    {
        "OMP_NUM_THREADS": "1",
        "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
        "PYPTO_RUN_VPTO_ONBOARD": "1",
        "PYPTO_VPTO_TIMEOUT": "900",
        "PYPTO_SKIP_RUNTIME_PIN_CHECK": "0",
    }.items()
)
_A5SIM_TARGETS = (
    "tests/st/runtime/ops/test_assemble.py tests/st/runtime/ops/test_gather.py "
    "tests/st/runtime/ops/test_gatherb.py tests/st/runtime/ops/test_prelu.py "
    "tests/st/runtime/ops/test_random.py tests/st/runtime/ops/test_sels.py "
    "tests/st/runtime/ops/test_tri.py "
    f"tests/st/runtime/framework_and_models/test_qwen3_decode_scope3_mixed.py {_DYN_PAGED_ATTN}"
)
_A5_DAILY_TARGETS = (
    "tests/st/runtime/ops/test_assemble.py tests/st/runtime/ops/test_gather.py "
    "tests/st/runtime/ops/test_random.py "
    f"tests/st/runtime/framework_and_models/test_qwen3_decode_scope3_mixed.py {_DYN_PAGED_ATTN}"
)
_A5_DAILY_KW = "not (test_tile_row_expand or test_fillpad_zero or test_fillpad_max or test_fillpad_min)"

_SUITE_LIST: tuple[SuiteSpec, ...] = (
    _s("ut-host", "pr", "host", "tests/ut tests/lint", host_workers=32),
    _s(
        "ut-ptoas",
        "pr",
        "host",
        "tests/ut/codegen",
        marker_expr="ptoas_compile",
        require_ptoas=True,
        host_workers=16,
        is_supplementary=True,
    ),
    _s(
        "ut-ptoas-sim",
        "pr",
        "host",
        "tests/ut/runtime/test_cpu_sim_target.py tests/ut/codegen/test_ptoas_planner_views.py",
        keyword_expr="test_cpu_sim_target or tcvt_",
        require_ptoas=True,
        host_workers=16,
        is_supplementary=True,
    ),
    _s(
        "st-codegen",
        "pr",
        "codegen",
        "tests/st/codegen",
        exclude=_PAGED_ATTN,
        codegen_only=True,
        host_workers=16,
    ),
    _s(
        "st-a2a3-shard-a",
        "pr",
        "a2a3",
        "tests/st/examples tests/st/harness tests/st/runtime",
        exclude=(
            "tests/st/runtime/ops tests/st/runtime/cross_core "
            f"tests/st/runtime/kernel tests/st/runtime/vpto {_GRAPH_EXEC}"
        ),
        deselect=_JIT_CACHE_XPROC,
        marker_expr="not multi_card",
        precompile_workers=16,
        device_workers=1,
    ),
    _s(
        "st-a2a3-shard-b",
        "pr",
        "a2a3",
        f"tests/st/runtime/ops tests/st/runtime/cross_core {_PAGED_ATTN}",
        marker_expr="not multi_card",
        precompile_workers=16,
        device_workers=1,
    ),
    _s(
        "st-a2a3-isolated",
        "pr",
        "a2a3",
        f"{_GRAPH_EXEC} {_JIT_CACHE_XPROC} tests/st/distributed/test_l2_multi_orch.py",
        marker_expr="not multi_card",
        forked=True,
        device_workers=1,
    ),
    _s(
        "st-a2a3-torch-npu",
        "pr",
        "a2a3",
        "tests/st/runtime/kernel",
        marker_expr="not multi_card",
        forked=True,
        device_workers=1,
        requires_torch_npu=True,
    ),
    _s(
        "st-a2a3-dist",
        "pr",
        "a2a3",
        "tests/st/distributed",
        exclude="tests/st/distributed/test_l2_multi_orch.py",
        device_workers=2,
        cards_per_worker=2,
        queue_timeout_sec=5400,
    ),
    _s(
        "st-a2a3-multicard",
        "pr",
        "a2a3",
        "tests/st/examples tests/st/harness tests/st/runtime",
        exclude="tests/st/runtime/vpto",
        marker_expr="multi_card",
        device_workers=1,
        cards_per_worker=2,
        max_time_sec=900,
    ),
    _s(
        "st-a5-onboard",
        "pr",
        "a5",
        _A5_ONBOARD_TARGETS,
        keyword_expr="not vpto or persistent or test_reg_extended_onboard",
        forked=True,
        precompile_workers=16,
        device_workers=4,
        prebuild_hooks=("vpto_reg_extended",),
        extra_env=_A5_ONBOARD_ENV,
        queue_timeout_sec=7200,
        max_time_sec=3600,
    ),
    _s(
        "st-sim",
        "pr",
        "a2a3sim,a5sim",
        "tests/st/runtime/ops/test_fillpad_inplace.py "
        "tests/st/runtime/ops/test_cast_saturation.py "
        "tests/st/runtime/cross_core/test_cross_core.py",
        forked=True,
        host_workers=16,
    ),
    _s("st-a5sim", "pr", "a5sim", _A5SIM_TARGETS, forked=True, host_workers=16),
    _s(
        "st-a5-daily",
        "daily",
        "a5",
        _A5_DAILY_TARGETS,
        keyword_expr=_A5_DAILY_KW,
        forked=True,
        device_workers=1,
        max_time_sec=3600,
    ),
    _s(
        "st-a5-dist-optin",
        "opt_in",
        "a5",
        "tests/st/distributed/test_l3_urma_async.py",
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
