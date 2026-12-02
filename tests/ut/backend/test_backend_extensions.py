# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Contracts for architecture extensions and the shared Ascend kernel ABI."""

import pytest
from pypto import DataType, ir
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
