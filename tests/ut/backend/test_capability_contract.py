# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Frontend and native support must agree for every public registry entry."""

import re
from pathlib import Path

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import Error, backend, ir, passes

caps = pl.capabilities
_TARGETS = backend.get_built_in_backends()
_ROOT = Path(__file__).resolve().parents[3]
_SPAN = ir.Span("capability_example.py", 12, 4)
_INTERNAL_LOWERING = frozenset(
    {
        ir.get_op("pld.system.session_view").name,
        ir.get_op("tile.bind_scale_addr").name,
        ir.get_op("tile.tget_scale_addr").name,
    }
)


def test_reserved_mat_view_contract():
    assert caps.get_contract(pl.tile.from_buffer).ir_ops == ("tile.bind_reserved_mat",)
    assert caps.is_supported(pl.tile.from_buffer, backend.BackendType.Ascend950)
    assert not caps.is_supported(pl.tile.from_buffer, backend.BackendType.Ascend910)


def test_contract_ids_and_public_op_coverage():
    ir_ids = set(
        re.findall(r'"(ir\.[a-z0-9_]+)"', (_ROOT / "include/pypto/backend/common/capability.h").read_text())
    )
    known_ids = ir_ids | {c.id for target in _TARGETS for c in target.get_capabilities()}
    contracts = caps.list_apis()
    for c in contracts:
        assert set(c.required_capabilities) | set(c.param_capabilities.values()) <= known_ids
        assert all(ir.is_op_registered(op) for op in c.ir_ops), c.name
    differing = {
        name
        for name in ir.get_public_op_names()
        if len({target.check_op_support(name).supported for target in _TARGETS}) > 1
    }
    covered = {op for contract in contracts for op in contract.ir_ops}
    covered.update(op for c in contracts for ops in c.param_ir_ops.values() for op in ops)
    assert differing - _INTERNAL_LOWERING <= covered


@pytest.mark.parametrize(
    ("public", "scoped", "op"),
    [
        ("relu", "tile.relu", "tile.relu"),
        ("move", "tile.move", "tile.move"),
        ("create_tile", "tile.create", "tile.create"),
        ("create_tensor", "tensor.create", "tensor.create"),
        ("set_quant_scalar", "system.set_quant_scalar", "system.set_quant_scalar"),
        ("tpop_from_aic", "system.tpop_from_aic", "tile.tpop_from_aic"),
    ],
)
def test_promoted_contracts(public, scoped, op):
    fn = getattr(pl, public)
    contract = caps.get_contract(fn)
    assert contract is caps.get_contract(f"pl.{public}") is caps.get_contract(f"pl.{scoped}")
    assert contract.ir_ops == (op,) and contract in caps.list_apis()
    assert contract.name == f"pl.{public}"
    matrix = caps.support_matrix()
    for target in _TARGETS:
        expected = target.check_op_support(op).supported
        assert caps.is_supported(fn, target) == expected
        assert matrix[contract.name][target.get_type_name()] == expected


@pytest.mark.parametrize("annotation", [pl.Reg, pl.RegKind])
def test_register_annotation_contract(annotation):
    contract = caps.get_contract(annotation)
    assert contract is caps.get_contract(f"pl.{annotation.__name__}")
    assert contract.required_capabilities == ("ir.reg_scope",)


@pytest.mark.parametrize("op", ["buffer.cast", "buffer.gather"])
def test_buffer_conversion_and_indexed_support(op):
    assert backend.get_backend_instance(backend.BackendType.Ascend910).check_op_support(op).supported
    target = backend.get_backend_instance(backend.BackendType.Ascend950)
    result = target.check_op_support(op)
    assert result.status == backend.OpSupportStatus.Unsupported and op in result.reason
    assert target.check_op_support("buffer.copy").supported


def test_every_composite_tile_rule_has_a_frontend_support_rule():
    path = _ROOT / "src/ir/transforms/lower_composite/lower_composite_rules.cpp"
    composites = re.findall(r'\{"(tile\.[^"]+)", &', path.read_text())
    assert composites
    for op in composites:
        assert any(target.check_op_support(op).supported for target in _TARGETS), op


def test_documented_operator_capability_ids():
    for fn in (pl.mx.quant_mx, pl.system.get_buf, pl.system.rls_buf):
        contract = caps.get_contract(fn)
        for capability in contract.required_capabilities:
            assert capability in (fn.__doc__ or "")


def test_matrix_and_filters_follow_native_backend():
    matrix = caps.support_matrix()
    for contract in caps.list_apis():
        expected = tuple(
            target
            for target in _TARGETS
            if all(target.has_capability(id_) for id_ in contract.required_capabilities)
            and all(target.check_op_support(op).supported for op in contract.ir_ops)
        )
        assert caps.supported_backends(contract.name) == expected
        for target in _TARGETS:
            assert caps.is_supported(contract.name, target) == (target in expected)
            assert matrix[contract.name][target.get_type_name()] == (target in expected)
            for param, cap in contract.param_capabilities.items():
                assert caps.is_supported(contract.name, target, param=param) == (
                    target in expected
                    and target.has_capability(cap)
                    and all(
                        target.check_op_support(op).supported for op in contract.param_ir_ops.get(param, ())
                    )
                )
    for target in _TARGETS:
        assert {c.name for c in caps.list_apis(backend=target, tier=caps.ApiTier.FEATURE_GATED)} == {
            c.name
            for c in caps.list_apis(tier=caps.ApiTier.FEATURE_GATED)
            if matrix[c.name][target.get_type_name()]
        }
    assert caps.supported_backends(pl.rsqrt, param="high_precision") == tuple(_TARGETS)
    assert caps.supported_backends(pl.rem, param="high_precision") == tuple(_TARGETS)
    assert caps.get_contract(pl.reg.add).name == "pl.reg.add"
    assert caps.get_contract(pl.simt.load).name == "pl.simt.load"
    assert caps.get_contract(pld.tensor.indexed_all_to_all_v) == caps.get_contract(
        "pld.tensor.indexed_all_to_all_v"
    )
    for spelling in pl.mx.__all__:
        assert caps.get_contract(getattr(pl.mx, spelling)) is caps.get_contract(f"pl.{spelling}")


@pytest.mark.parametrize(
    ("language", "yes", "no"), [("en", "Yes", "No"), ("zh", "\u652f\u6301", "\u4e0d\u652f\u6301")]
)
def test_documented_capabilities_match_backend(language, yes, no):
    table = (_ROOT / f"docs/{language}/user/appendix/00-feature-matrix.md").read_text()
    rows = re.findall(r"^\| `((?:ascend|ir)\.[a-z0-9_]+)` \| ([^|]+) \| ([^|]+) \|$", table, re.M)
    targets = [
        backend.get_backend_instance(t)
        for t in (backend.BackendType.Ascend910, backend.BackendType.Ascend950)
    ]
    expected = {
        id_ for c in caps.list_apis() for id_ in (*c.required_capabilities, *c.param_capabilities.values())
    }
    expected.update(cap.id for b in targets for cap in b.get_capabilities())
    assert {id_ for id_, _, _ in rows} == expected
    for id_, *values in rows:
        assert values == [yes if target.has_capability(id_) else no for target in targets]


def _program(
    body: ir.Stmt, params: tuple[ir.Var, ...] = (), kind: ir.FunctionType = ir.FunctionType.InCore
) -> ir.Program:
    fn = ir.Function("kernel", [(p, ir.ParamDirection.In) for p in params], [], body, _SPAN, type=kind)
    return ir.Program([fn], "Example", _SPAN)


def _check_call(name: str, target: backend.BackendType, args: tuple[ir.Var, ...] = (), **kwargs: object):
    call = ir.Call(ir.get_op(name), list(args), kwargs, ir.ScalarType(pl.INDEX), _SPAN)
    params = tuple({var.name_hint: var for var in args}.values())
    prog = _program(ir.EvalStmt(call, _SPAN), params)
    return caps.check_program(prog, target)


@pytest.mark.parametrize("target", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
@pytest.mark.parametrize("engine", ["URMA", "RDMA"])
@pytest.mark.parametrize("direction", ["put", "get"])
def test_async_session_engine_support_is_checked_before_codegen(target, engine, direction, tmp_path):
    # A registered emitter cannot imply that every engine works on that target.
    # Exercise normal DSL construction, including URMA's implicit default.
    constructor = "pld.system.make_session(pld.get_comm_ctx(src))"
    if engine == "RDMA":
        constructor = "pld.system.make_session(pld.get_comm_ctx(src), scratch, engine=pld.CommEngine.RDMA)"
    program = pl.parse_program(f"""
@pl.program
class Transfer:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, dst: pld.DistributedTensor[[1, 64], pl.FP32],
               src: pld.DistributedTensor[[1, 64], pl.FP32]):
        scratch = pl.tile.create([1, 512], pl.UINT8, target_memory=pl.Mem.Vec)
        session = {constructor}
        pair = pld.tensor.{direction}_async_event(dst, 1, src, session)
        pld.system.defer_wait_event(pair[1], session)
""")
    diagnostics = caps.check_program(program, target)
    supported = (engine == "RDMA") == (target == backend.BackendType.Ascend910)
    if supported:
        assert diagnostics == []
    else:
        assert any("make_session" in d.message and engine in d.message for d in diagnostics)
        # The public compile path must fail in its capability pass, before PTO codegen.
        with pytest.raises(Error, match="BackendCapabilitiesValid"):
            ir.compile(program, backend_type=target, output_dir=str(tmp_path), skip_ptoas=True)


@pytest.mark.parametrize("target", [backend.BackendType.Ascend910, backend.BackendType.Ascend950])
@pytest.mark.parametrize(
    "api",
    [
        pld.system.make_session,
        pld.tensor.put_async_event,
        pld.tensor.get_async_event,
        pld.system.defer_wait_event,
    ],
)
def test_shared_async_api_discovery_is_engine_aware(target, api):
    assert caps.is_supported(api, target)
    assert caps.is_supported(api, target, param="RDMA") == (target == backend.BackendType.Ascend910)
    assert caps.is_supported(api, target, param="URMA") == (target == backend.BackendType.Ascend950)


@pytest.mark.parametrize(
    "name",
    [
        "tensor.matmul_mx",
        "tensor.quant_mx",
        "tile.quant",
        "tile.tmov_x2zz",
        "system.get_buf",
        "system.rls_buf",
        "pld.tensor.put_async",
        "pld.tensor.indexed_all_to_all_v",
    ],
)
def test_feature_errors_preserve_user_span_and_target(name):
    diagnostics = _check_call(name, backend.BackendType.Ascend910)
    assert len(diagnostics) == 1
    error = diagnostics[0]
    assert error.rule_name == "BackendCapabilitiesValid" and error.error_code == 1
    assert error.span.to_string() == _SPAN.to_string()
    assert error.severity == passes.DiagnosticSeverity.Error
    assert name in error.message and "910" in error.message


@pytest.mark.parametrize("op", ["read", "write"])
def test_scalar_dcache_bypass_is_an_a5_tensor_access_option(op):
    for target in (backend.BackendType.Ascend910, backend.BackendType.Ascend950):
        a5 = target == backend.BackendType.Ascend950
        assert caps.is_supported(f"pl.tensor.{op}", target)
        assert caps.is_supported(f"pl.tensor.{op}", target, param="dcache_bypass") == a5
        assert not _check_call(f"tensor.{op}", target, cache=int(pl.CachePolicy.DEFAULT))
        diagnostics = _check_call(f"tensor.{op}", target, cache=int(pl.CachePolicy.DCACHE_BYPASS))
        assert len(diagnostics) == (0 if a5 else 1)
        if diagnostics:
            assert "DCache bypass requires an A5" in diagnostics[0].message


def test_remote_load_cache_policy_capability():
    assert caps.get_contract(pld.tile.remote_load) is caps.get_contract("pld.remote_load")
    for target in (backend.BackendType.Ascend910, backend.BackendType.Ascend950):
        assert caps.is_supported(pld.remote_load, target)
        assert caps.is_supported(pld.tile.remote_load, target, param="extended_cache_policy") == (
            target == backend.BackendType.Ascend950
        )


def test_target_specific_parameters_and_device_context():
    a = backend.BackendType.Ascend910
    b = backend.BackendType.Ascend950
    source = ir.Var("lhs", ir.TensorType([16, 32], pl.FP8E4M3FN), _SPAN)
    assert "operand dtypes" in _check_call("tensor.matmul", a, (source, source))[0].message
    assert not _check_call("tensor.matmul", b, (source, source))
    invalid = ir.Var("rhs", ir.TensorType([32, 16], pl.INT32), _SPAN)
    assert "supported Cube operand pair" in _check_call("tensor.matmul", b, (source, invalid))[0].message
    assert "tf32_mode" in _check_call("tensor.matmul", a, tf32_mode="round_even")[0].message
    assert (
        "normal_first_victim"
        in _check_call("tile.load", a, cache=int(pl.CachePolicy.NORMAL_FIRST_VICTIM))[0].message
    )
    assert "PIPE_S" in _check_call("system.set_intra_block", a, pipe=int(pl.PipeType.S))[0].message
    assert "event_id" in _check_call("system.wait_intra_block", a, event_id=16)[0].message
    for engine in (ir.CommEngine.CCU_SCHED, ir.CommEngine.CCU_MS):
        assert "CCU" in _check_call("pld.tensor.allgather", a, engine=int(engine))[0].message
        assert not _check_call("pld.tensor.allgather", b, engine=int(engine))
        assert not caps.is_supported(pld.tensor.allgather, a, param=engine.name)
        assert caps.is_supported(pld.tensor.allgather, b, param=engine.name)
    dst = ir.Var("dst", ir.TensorType([16, 32], pl.BF16), _SPAN)
    assert not _check_call("tensor.assemble", b, (dst,), atomic=int(pl.AtomicType.Add))
    assert "bf16" in _check_call("pld.tensor.put", b, (dst,), atomic=int(pl.AtomicType.Add))[0].message
    target = backend.get_backend_instance(a)
    packed = ir.TensorType([16, 32], pl.FP4E2M1X2)
    assert target.check_type_support(packed, False).supported
    assert not target.check_type_support(packed).supported
    assert backend.get_backend_instance(b).check_type_support(packed).supported
    carrier = ir.Var("carrier", packed, _SPAN)
    host = _program(ir.ReturnStmt([], _SPAN), (carrier,), kind=ir.FunctionType.Orchestration)
    assert not ir.check_backend_support(host, a)
    region = ir.InCoreScopeStmt(body=ir.EvalStmt(carrier, _SPAN), span=_SPAN)
    crossing = _program(region, (carrier,), kind=ir.FunctionType.Orchestration)
    packed_errors = ir.check_backend_support(crossing, a)
    assert len(packed_errors) == 1 and packed_errors[0].span.to_string() == _SPAN.to_string()
    assert not ir.check_backend_support(crossing, b)
    assert target.check_op_support("tile.sin").supported
    assert target.check_op_support("tile.select").supported
    assert target.check_op_support("tile.batch_matmul").supported
    assert target.check_op_support("tile.scatter_update").supported
    assert target.check_op_support("tensor.aic_gather").supported
    assert target.check_op_support("tensor.aiv_shard").supported


def test_unresolved_store_waits_for_tile_memory_inference():
    tile = ir.Var("value", ir.TileType([16, 16], pl.FP32), _SPAN)
    dst = ir.Var("out", ir.TensorType([16, 16], pl.FP32), _SPAN)
    call = ir.op.tile.store(tile, [0, 0], dst)
    for target in _TARGETS:
        assert target.check_op_support(call).status == backend.OpSupportStatus.Unknown
        assert not ir.check_backend_support(_program(ir.EvalStmt(call, _SPAN), (tile, dst)), target)


@pytest.mark.parametrize("dtype", [pl.FP32, pl.INT64, pl.fp4e2m1x2])
def test_vec_store_layout_mismatch_requires_lowering(dtype):
    view = ir.TileView(blayout=ir.TileLayout.col_major, slayout=ir.TileLayout.none_box)
    tile = ir.Var(
        "value", ir.TileType([32, 16], dtype, tile_view=view, memory_space=ir.MemorySpace.Vec), _SPAN
    )
    dst = ir.Var("out", ir.TensorType([32, 16], dtype), _SPAN)
    call = ir.op.tile.store(tile, [0, 0], dst)
    for target in _TARGETS:
        # Capability verification runs before layout repair. A 32-bit tile
        # can still be transposed. TTRANS excludes 64-bit elements and packed FP4.
        result = target.check_op_support(call)
        expected = (
            backend.OpSupportStatus.Unknown if dtype == pl.FP32 else backend.OpSupportStatus.Unsupported
        )
        assert result.status == expected
        assert "tile.store" in result.reason and "ND" in result.reason and "DN" in result.reason


def test_compile_and_explicit_backend_verification(tmp_path):
    @pl.program
    class Tokens:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self):
            pl.system.get_buf(1, pipe=pl.PipeType.V)
            pl.system.rls_buf(1, pipe=pl.PipeType.V)

    backend.reset_for_testing()
    assert not backend.is_backend_configured()
    assert ir.check_backend_support(Tokens, backend.BackendType.Ascend950) == []
    assert not backend.is_backend_configured()
    assert passes.PassPipeline().run(Tokens)
    backend.set_backend_type(backend.BackendType.Ascend910)
    errors = ir.check_backend_support(Tokens)
    assert len(errors) == 2
    assert all(d.span.filename.endswith("test_capability_contract.py") for d in errors)
    assert ir.check_backend_support(Tokens, backend.get_backend_instance(backend.BackendType.Ascend950)) == []
    assert passes.PassPipeline().run(Tokens)
    props = passes.IRPropertySet()
    props.insert(passes.IRProperty.BackendCapabilitiesValid)
    with pytest.raises(Error, match="BackendCapabilitiesValid"):
        passes.run_verifier(props)(Tokens)

    seen: list[str] = []
    trace = passes.CallbackInstrument(before_pass=lambda p, _: seen.append(p.get_name()))
    with (
        passes.PassContext([trace], passes.VerificationLevel.BASIC),
        pytest.raises(Error, match="BackendCapabilitiesValid") as exc,
    ):
        ir.compile(Tokens, backend_type=backend.BackendType.Ascend910, output_dir=str(tmp_path))
    assert seen[-2:] == ["Simplify", "VerifyBackendCapabilities"]
    assert "system.get_buf is not supported on backend '910'" in str(exc.value)

    # Explicit PassManager backend must be honored even when global BackendConfig is unset.
    backend.reset_for_testing()
    a2a3 = backend.get_backend_instance(backend.BackendType.Ascend910)
    with pytest.raises(Error, match="BackendCapabilitiesValid"):
        ir.PassManager.get_strategy(backend=a2a3, verify_backend_capabilities=True).run_passes(Tokens)
    assert not backend.is_backend_configured()


def test_compile_folds_dead_a5_ops_before_capability_check(tmp_path):
    dead_token = pl.parse_program("""
@pl.program
class DeadToken:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, dst: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        if False:
            pl.system.get_buf(1, pipe=pl.PipeType.V)
        tile = pl.tile.full([16, 16], dtype=pl.FP32, value=1.0)
        pl.tile.store(tile, [0, 0], dst)
""")

    target = backend.BackendType.Ascend910
    # The parsed branch still contains the unsupported op when queried directly.
    (error,) = ir.check_backend_support(dead_token, target)
    assert "system.get_buf" in error.message
    with passes.PassContext([], passes.VerificationLevel.BASIC):
        ir.compile(dead_token, backend_type=target, output_dir=str(tmp_path), skip_ptoas=True)


def test_register_scope_hardware_loop_support():
    @pl.program
    class RegisterLoop:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(self):
            src = pl.tile.full([128], dtype=pl.FP32, value=1.0)
            dst = pl.tile.full([128], dtype=pl.FP32, value=0.0)
            with pl.reg_scope():
                for i in pl.hardware_loop(2):
                    value = pl.reg.load(src, offset=i * 64, lanes=64)
                    _ = pl.reg.store(dst, offset=i * 64, value=value)

    iv = ir.Var("i", ir.ScalarType(pl.INDEX), _SPAN)
    plain_loop = ir.ForStmt(
        iv,
        ir.ConstInt(0, pl.INDEX, _SPAN),
        ir.ConstInt(2, pl.INDEX, _SPAN),
        ir.ConstInt(1, pl.INDEX, _SPAN),
        [],
        ir.ControlFlowBody(ir.SeqStmts([], _SPAN), [], _SPAN),
        [],
        _SPAN,
        ir.ForKind.Sequential,
        None,
        ir.HardwareLoopPolicy.Require,
    )

    a5 = backend.BackendType.Ascend950
    assert caps.supported_backends(pl.hardware_loop) == (backend.get_backend_instance(a5),)
    assert ir.check_backend_support(RegisterLoop, a5) == []
    plain_errors = ir.check_backend_support(_program(plain_loop), a5)
    assert len(plain_errors) == 1 and "hardware_loop outside reg_scope" in plain_errors[0].message
    errors = ir.check_backend_support(RegisterLoop, backend.BackendType.Ascend910)
    assert any("reg_scope" in d.message for d in errors)
    assert any("hardware_loop" in d.message for d in errors)
    backend.set_backend_type(a5)
    ir.PassManager.get_strategy(verify_backend_capabilities=True).run_passes(RegisterLoop)


def test_scope_function_and_layout_diagnostics():
    target = backend.BackendType.Ascend910
    body = ir.ReturnStmt([], _SPAN)
    region = ir.RegScopeStmt("", body, _SPAN)
    dims: list[ir.Expr] = [ir.ConstInt(value, pl.INDEX, _SPAN) for value in (32, 1, 1)]
    simt = ir.SimtScopeStmt(dims, body, _SPAN)
    for program, reason in (
        (_program(region), "reg_scope"),
        (_program(simt), "simt_scope"),
        (_program(body, kind=ir.FunctionType.VF), "VF function"),
        (_program(body, kind=ir.FunctionType.SIMT), "SIMT function"),
    ):
        errors = ir.check_backend_support(program, target)
        assert len(errors) == 1 and reason in errors[0].message
        assert errors[0].span.to_string() == _SPAN.to_string()
        assert not ir.check_backend_support(program, backend.BackendType.Ascend950)

    @pl.program
    class ScopePolicy:
        @pl.function
        def main(self, x: pl.Tensor[[32, 32], pl.FP32]):
            with pl.at(level=pl.Level.CORE_GROUP):
                pl.set_cache_policy(x, pl.CachePolicy.NORMAL_FIRST_VICTIM)
                _ = pl.load(x, [0, 0], [32, 32])

    layout = ir.TensorType([32, 32], pl.FP8E8M0, tensor_view=ir.TensorView(layout=pl.mx.MX_A_ND))
    layout_result = backend.get_backend_instance(target).check_type_support(layout, False)
    assert not layout_result.supported and "MX_A_ND" in layout_result.reason.upper()
    assert "normal_first_victim" in ir.check_backend_support(ScopePolicy, target)[0].message
    assert not ir.check_backend_support(ScopePolicy, backend.BackendType.Ascend950)


def test_mx_spelling_roundtrips_to_the_same_ir():
    source = """@pl.program
class Quant:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, src: pl.Tensor[[16, 64], pl.BF16], scale: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ]):
        tile = pl.load(src, [0, 0], [16, 64])
        data, scales = pl.quant_mx(tile, group_axis=1, dtype=pl.FP4E2M1X2)
        return data, scales
"""
    nested = source
    for name in ("quant_mx", "MX_A_ZZ", "FP4E2M1X2"):
        nested = nested.replace(f"pl.{name}", f"pl.mx.{name}")
    ir.assert_structural_equal(pl.parse_program(source), pl.parse_program(nested))


@pytest.mark.parametrize("dtype", ["FP4E2M1X2", "FP4E1M2X2"])
def test_mx_dtype_accessor_matches_top_level(dtype):
    source = f"""@pl.program
class Size:
    @pl.function
    def main(self):
        return pl.{dtype}.get_byte()
"""
    ir.assert_structural_equal(
        pl.parse_program(source), pl.parse_program(source.replace(f"pl.{dtype}", f"pl.mx.{dtype}"))
    )


@pytest.mark.parametrize("context", ["device", "host", "incore_scope", "shared", "recursive", "uncalled"])
def test_inline_helpers_inherit_callers_context(context):
    def call(name: str) -> ir.EvalStmt:
        return ir.EvalStmt(ir.Call(ir.GlobalVar(name), [], {}, ir.VoidType(), _SPAN), _SPAN)

    # Only the inner helper sees the packed type. Call results and caller
    # signatures cannot reveal it without following both GlobalVar edges.
    packed = ir.op.tensor.create([16, 32], pl.FP4E2M1X2, span=_SPAN)
    body: ir.Stmt = ir.EvalStmt(packed, _SPAN)
    if context == "recursive":
        body = ir.SeqStmts([body, call("outer")], _SPAN)
    inner = ir.Function("inner", [], [], body, _SPAN, ir.FunctionType.Inline)
    outer = ir.Function("outer", [], [], call("inner"), _SPAN, ir.FunctionType.Inline)
    functions = [inner, outer]
    if context in ("host", "shared"):
        functions.append(ir.Function("host", [], [], call("outer"), _SPAN, ir.FunctionType.Orchestration))
    if context in ("device", "shared", "recursive"):
        functions.append(ir.Function("kernel", [], [], call("outer"), _SPAN, ir.FunctionType.InCore))
    if context == "incore_scope":
        scope = ir.InCoreScopeStmt(body=call("outer"), span=_SPAN)
        functions.append(ir.Function("host", [], [], scope, _SPAN, ir.FunctionType.Orchestration))
    errors = ir.check_backend_support(
        ir.Program(functions, "InlineCalls", _SPAN), backend.BackendType.Ascend910
    )
    if context in ("host", "uncalled"):
        assert not errors
    else:
        assert len(errors) == 1 and "packed" in errors[0].message


def test_device_condition_checks_cast_and_literal_types():
    @pl.program
    class Condition:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self, x: pl.Scalar[pl.INT32]):
            if pl.cast(x, pl.INT4) == pl.const(0, pl.INT4):
                return

    errors = ir.check_backend_support(Condition, backend.BackendType.Ascend910)
    assert len(errors) == 2
    assert all("4-bit dtype int4" in error.message for error in errors)


def test_shared_inline_reports_each_unsupported_call_once():
    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.Inline)
        def helper(self):
            pl.system.get_buf(1, pipe=pl.PipeType.V)

        @pl.function(type=pl.FunctionType.Orchestration)
        def host(self):
            self.helper()

        @pl.function(type=pl.FunctionType.InCore)
        def kernel(self):
            self.helper()

    errors = ir.check_backend_support(Shared, backend.BackendType.Ascend910)
    assert len(errors) == 1 and "system.get_buf" in errors[0].message
