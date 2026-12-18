# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Contracts for architecture extensions and the shared Ascend kernel ABI."""

import pickle
from typing import cast

import pytest
from pypto import DataType, ir
from pypto.backend import driver
from pypto.ir.op import tile
from pypto.pypto_core import backend, passes


def _target(target_type: backend.BackendType) -> backend.Backend:
    return backend.get_backend_instance(target_type)


def _call(name: str, kwargs: dict[str, object] | None = None) -> ir.Call:
    # Explicit result types let the tests isolate ABI analysis from op type
    # deduction, including when constructing intentionally invalid metadata.
    span = ir.Span.unknown()
    return ir.Call(ir.get_op(name), [], kwargs or {}, ir.ScalarType(DataType.INDEX), span)


def _function(
    *calls: ir.Call,
    name: str = "kernel",
    func_type: ir.FunctionType = ir.FunctionType.AIV,
    attrs: dict[str, object] | None = None,
) -> ir.Function:
    span = ir.Span.unknown()
    statements: list[ir.Stmt] = [ir.EvalStmt(call, span) for call in calls]
    return ir.Function(name, [], [], ir.SeqStmts(statements, span), span, type=func_type, attrs=attrs)


@pytest.mark.parametrize(
    ("target_type", "name"),
    [(backend.BackendType.Ascend910, "910"), (backend.BackendType.Ascend950, "950")],
)
def test_backend_identity_and_optional_pass_context_target(target_type, name):
    ctx = passes.PassContext([])
    target = _target(target_type)
    assert target.get_arch_family() == "ascend"
    assert target.get_type_name() == name
    assert ctx.try_get_backend() is None
    with pytest.raises(ValueError, match="Backend type not configured"):
        ctx.get_backend()

    backend.set_backend_type(target_type)
    assert ctx.try_get_backend() is ctx.get_backend() is target


@pytest.mark.parametrize("target_type", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
def test_name_and_call_support(target_type):
    target = _target(target_type)
    is_910 = target_type == backend.BackendType.Ascend910
    status = backend.OpSupportStatus

    assert target.check_op_support(op_name="tile.cmp").status == status.Supported
    mx = target.check_op_support("tile.matmul_mx")
    assert isinstance(mx, backend.OpSupportResult)
    assert mx.supported == (not is_910)
    assert mx.reason == ("tile.matmul_mx is not supported on backend '910'" if is_910 else "")

    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([16, 32], DataType.INT32), span)
    for mode in range(6):
        call = ir.Call(ir.get_op("tile.cmp"), [src, src], {"cmp_type": mode}, src.type, span)
        result = target.check_op_support(call=call)
        supported = mode < 2 or not is_910
        assert result.status == (status.Supported if supported else status.Unsupported)
        assert result.supported == supported
        if supported:
            assert result.reason == ""
        else:
            assert "EQUALITY mask" in result.reason

    unknown = target.check_op_support(_call("tile.cmp"))
    assert unknown.status == status.Unknown
    assert not unknown.supported
    assert unknown.reason

    missing_cmp_type = target.check_op_support(ir.Call(ir.get_op("tile.cmp"), [src, src], {}, src.type, span))
    assert missing_cmp_type.status == status.Unknown
    assert not missing_cmp_type.supported
    assert missing_cmp_type.reason

    bf16_src = ir.Var("bf16_src", ir.TileType([16, 32], DataType.BF16), span)
    fp32_dst = ir.TileType([16, 32], DataType.FP32)
    unresolved_move = target.check_op_support(ir.Call(ir.get_op("tile.move"), [bf16_src], {}, fp32_dst, span))
    assert unresolved_move.status == status.Unknown
    assert not unresolved_move.supported
    assert unresolved_move.reason


@pytest.mark.parametrize("block_op", ["tile.get_block_idx", "buffer.get_block_num"])
@pytest.mark.parametrize("lane_op", ["tile.get_subblock_idx", "buffer.get_subblock_idx"])
def test_hidden_parameters_and_target_specific_abi(block_op, lane_op):
    func = _function(
        _call("tile.load", {"cache": int(ir.CachePolicy.BYPASS)}),
        _call("prefetch.make_context"),
        _call("pld.system.defer_wait"),
        _call("pld.system.make_session"),
        _call(block_op),
        _call(lane_op),
        attrs={"dual_aiv_dispatch": True},
    )
    backend.set_backend_type(backend.BackendType.Ascend910)
    current_abi = backend.analyze_ascend_kernel_abi(func)
    # An explicit target overrides the global default without changing it.
    other_abi = backend.analyze_ascend_kernel_abi(func, _target(backend.BackendType.Ascend950))
    for abi in (current_abi, other_abi):
        assert abi.uses_l2_bypass_load
        assert abi.uses_sdma_workspace
        assert abi.uses_deferred_completion
        assert abi.uses_urma_transfer
        assert abi.uses_raw_dispatch_args
        assert abi.uses_spmd_block_ops
        assert abi.uses_subblock_param
        assert abi.requires_dual_aiv_dispatch
        assert abi.fixed_subblock_id is None
    assert current_abi.uses_l2_cache_offset
    assert not other_abi.uses_l2_cache_offset
    assert not current_abi.needs_runtime_aiv_lane_prologue_strip
    assert other_abi.needs_runtime_aiv_lane_prologue_strip
    assert backend.get_backend_type() == backend.BackendType.Ascend910


@pytest.mark.parametrize(
    ("op", "deferred", "urma"),
    [("pld.system.defer_wait", True, False), ("pld.tensor.put_async", False, True)],
)
def test_either_async_feature_requires_raw_dispatch_args(op, deferred, urma):
    func = _function(_call(op), _call("tile.load"))
    abi = backend.analyze_ascend_kernel_abi(func, _target(backend.BackendType.Ascend910))
    assert abi.uses_deferred_completion is deferred
    assert abi.uses_urma_transfer is urma
    assert abi.uses_raw_dispatch_args
    assert not abi.uses_l2_bypass_load
    assert not abi.uses_l2_cache_offset


def test_deferred_gm_slots_require_opted_in_a5_aiv():
    # The scalar never occupies a tensor dispatch slot. The unused tensor does.
    span = ir.Span.unknown()
    unused = ir.Var("unused", ir.TensorType([16, 16], DataType.FP32), span)
    n = ir.Var("n", ir.ScalarType(DataType.INT32), span)
    x = ir.Var("x", ir.TensorType([16, 16], DataType.BF16), span)
    load = tile.load(x, [0, 0], [16, 16], target_memory=ir.MemorySpace.Vec)
    body = ir.AssignStmt(ir.Var("loaded", load.type, span), load, span)

    def analyze(target, core=ir.FunctionType.AIV, enabled=True):
        attrs = {"defer_gm_addresses": True} if enabled else {}
        func = ir.Function("load", [unused, n, x], [], body, span, type=core, attrs=attrs)
        return backend.analyze_ascend_kernel_abi(func, _target(target))

    a5 = backend.BackendType.Ascend950
    opted_in = analyze(a5)
    assert opted_in.deferred_gm_slots == {1: DataType.BF16}
    assert opted_in.uses_raw_dispatch_args
    for abi in (
        analyze(a5, enabled=False),
        analyze(a5, ir.FunctionType.AIC),
        analyze(backend.BackendType.Ascend910),
    ):
        assert not abi.deferred_gm_slots
        assert not abi.uses_raw_dispatch_args


@pytest.mark.parametrize(
    ("name", "func_type", "counts", "fixed_lane"),
    [
        ("kernel", ir.FunctionType.AIV, (1, 2), None),
        ("kernel__aiv1", ir.FunctionType.AIV, (0, 0), 1),
        ("kernel__aiv1", ir.FunctionType.AIC, (0, 0), None),
        ("kernel__aiv1", ir.FunctionType.InCore, (0, 0), None),
    ],
)
def test_split_fifo_bridge_and_fixed_lane(name, func_type, counts, fixed_lane):
    func = _function(
        _call("tile.tpush_to_aic", {"split": 1}),
        _call("tile.tpush_to_aic", {"split": 0}),
        _call("tile.tpop_from_aic", {"split": 2}),
        _call("tile.tpop_from_aic", {"split": 1}),
        _call("tile.tpop_from_aic"),
        name=name,
        func_type=func_type,
        attrs={"split": 1},
    )
    for target_type, expected in (
        (backend.BackendType.Ascend910, counts),
        (backend.BackendType.Ascend950, (0, 0)),
    ):
        abi = backend.analyze_ascend_kernel_abi(func, _target(target_type))
        assert abi.requires_dual_aiv_dispatch
        assert abi.fixed_subblock_id == fixed_lane
        assert (abi.runtime_split_fifo_push_count, abi.runtime_split_fifo_pop_count) == expected
        assert abi.needs_runtime_split_fifo_bridge == any(expected)


@pytest.mark.parametrize("split", [0, 1])
def test_gm_fifo_acquire_selects_runtime_lane_on_a2a3(split):
    func = _function(_call("system.talloc_to_aic", {"split": split}), attrs={"dual_aiv_dispatch": True})
    for target in (backend.BackendType.Ascend910, backend.BackendType.Ascend950):
        abi = backend.analyze_ascend_kernel_abi(func, _target(target))
        assert abi.needs_runtime_split_fifo_bridge == (target == backend.BackendType.Ascend910 and split == 1)
        assert (abi.runtime_split_fifo_push_count, abi.runtime_split_fifo_pop_count) == (0, 0)


@pytest.mark.parametrize("bad_split", [True, False, "up/down", 0.125])
def test_split_fifo_preserves_invalid_kwarg_error(bad_split):
    # Explicit no-split dual dispatch still bridges split FIFO endpoints on 910.
    func = _function(_call("tile.tpop_from_aic", {"split": bad_split}), attrs={"dual_aiv_dispatch": True})
    with pytest.raises(RuntimeError, match="cross-core split attribute must be an integer") as error:
        backend.analyze_ascend_kernel_abi(func, _target(backend.BackendType.Ascend910))
    assert str(error.value) == f"kernel: cross-core split attribute must be an integer, got {bad_split!r}"
    # 950 does not inspect endpoint metadata for a runtime FIFO bridge.
    assert not backend.analyze_ascend_kernel_abi(
        func, _target(backend.BackendType.Ascend950)
    ).needs_runtime_split_fifo_bridge


def test_backend_type_serialization():
    canonical = backend.BackendType.Ascend910
    assert canonical.name == "Ascend910"
    assert canonical.value == 0
    assert backend.BackendType.Ascend950.value == 1
    assert pickle.loads(pickle.dumps(canonical)) is canonical


@pytest.mark.parametrize("is_910", [True, False])
def test_ascend_extension_values(is_910):
    arch = backend.BackendType.Ascend910 if is_910 else backend.BackendType.Ascend950
    target_backend = backend.get_backend_instance(arch)
    target = backend.get_ascend_target_spec(target_backend)
    cross_core = backend.get_ascend_cross_core_spec(target_backend)
    l0 = backend.get_ascend_l0_spec(target_backend)
    urma = backend.get_ascend_urma_spec(target_backend)
    assert target is not None and cross_core is not None and l0 is not None
    # The scatter adapter is supported on 950, which registers the URMA extension.
    if is_910:
        assert urma is None
    else:
        assert isinstance(urma, backend.AscendUrmaSpec)
        assert urma.scatter_scratch_bytes > 0
    assert target.pto_target_arch == target_backend.get_target_name() == ("a2a3" if is_910 else "a5")
    assert (
        target.default_sim_platform
        == target_backend.get_default_sim_platform()
        == ("a2a3sim" if is_910 else "a5sim")
    )
    assert target.launch_spec_core_count_method == "set_block_num"
    assert target.extra_ptoas_flags == ["--pto-arch", "a3" if is_910 else "a5"]
    assert target.honors_high_precision_algorithm != is_910
    assert target.requires_level3_tmp_scratch == is_910
    assert target.requires_sdma_for_host_peers == is_910
    assert target.supports_packed_fp4_incore != is_910
    assert target.l2_cache_line_bytes == 512
    assert (
        target.recommended_innermost_dim_bytes
        == target.gm_access_granularity_bytes
        == (512 if is_910 else 128)
    )
    assert cross_core.requires_gm_pipe_buffer == is_910
    assert cross_core.supports_local_pipe_depth == is_910
    assert cross_core.supports_c2v_fixpipe_epilogue != is_910
    assert cross_core.get_c2v_consumer_ring_slot_count(slot_num=4, local_slot_num=2) == (2 if is_910 else 4)
    assert cross_core.requires_split_load_tpop_workaround == is_910
    assert cross_core.requires_vto_c_fractal_adapt != is_910
    assert cross_core.splits_cube_to_vector_transport_in_hardware != is_910
    assert l0.acc_to_nz_gm_store_max_cols == 4095
    assert l0.requires_low_precision_mat_scratch == is_910
    assert backend.get_backend_instance(arch) is target_backend
    assert not backend.is_backend_configured()
    backend.set_backend_type(arch)
    assert backend.get_backend() is target_backend
    assert backend.get_ascend_target_spec() is target
    assert backend.get_ascend_cross_core_spec() is cross_core
    assert backend.get_ascend_l0_spec() is l0
    assert backend.get_ascend_urma_spec() is urma


def test_unconfigured_pipeline_inspection_preserves_backend_state():
    with pytest.raises(ValueError, match="Backend type not configured"):
        backend.get_backend()
    fallback = ir.PassManager.get_strategy()
    explicit = ir.PassManager.get_strategy(backend=backend.Backend910.instance())
    assert fallback.pass_names == explicit.pass_names
    assert not backend.is_backend_configured()


@pytest.mark.parametrize("configured", [None, backend.BackendType.Ascend910, backend.BackendType.Ascend950])
@pytest.mark.parametrize("arch", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
def test_capacity_queries_use_owning_soc(configured, arch):
    if configured is not None:
        backend.set_backend_type(configured)
    target_backend = backend.get_backend_instance(arch)
    capacities = {}
    for die in target_backend.soc.die_counts:
        for cluster in die.cluster_counts:
            for core in cluster.core_counts:
                for mem in core.mems:
                    capacities.setdefault(mem.mem_type, mem.mem_size)
    for space in ir.MemorySpace.__members__.values():
        assert target_backend.get_mem_size(space) == capacities.get(space, 0)
    assert target_backend.get_mem_size(ir.MemorySpace.LeftScale) == (
        4096 if arch == backend.BackendType.Ascend950 else 0
    )
    assert target_backend.get_mem_size(ir.MemorySpace.Scaling) == (
        4096 if arch == backend.BackendType.Ascend950 else 2048
    )
    assert target_backend.get_mem_size(ir.MemorySpace.ScalarLocal) == 0
    assert backend.is_backend_configured() == (configured is not None)
    if configured is not None:
        assert backend.get_backend_type() == configured


def test_compile_driver_registration(monkeypatch):
    class OtherBackend:
        def get_arch_family(self):
            return "other"

    other = cast(backend.Backend, OtherBackend())
    monkeypatch.setattr(driver, "_drivers", {})
    with pytest.raises(ValueError, match="No compile driver registered.*other"):
        driver.get_compile_driver(other)
    ascend = driver.get_compile_driver(backend.Backend910.instance())
    assert isinstance(ascend, driver.AscendPtoCompileDriver)
    assert driver.get_compile_driver(backend.Backend950.instance()) is ascend
    driver.register_compile_driver("other", ascend)
    assert driver.get_compile_driver(other) is ascend


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
