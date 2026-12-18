# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""CPU coverage for explicit CCU registration and per-dispatch domain binding."""

import ast

import pypto.language as pl
import pytest
from pypto import Error, ir
from pypto.backend.pto_backend import generate
from pypto.ir import DistributedConfig
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.pypto_core import passes
from pypto.pypto_core.backend import BackendType


def overlapping_domains(
    *,
    bad_signal=False,
    missing_rank=False,
    cyclic_order=False,
    submit=False,
    two_domains=False,
    mixed_modes=False,
):
    functions = []
    groups = {0: ("a", "z"), 1: ("a", "b", "z"), 2: ("b", "z")}
    if two_domains:
        groups = {0: ("z",), 1: ("b", "z"), 2: ("b", "z")}
    if cyclic_order:
        groups = {0: ("a", "z"), 1: ("b", "a", "z"), 2: ("z", "b")}
    if mixed_modes:
        groups = {0: ("a", "b"), 1: ("a", "b")}
    for rank, names in groups.items():
        inputs = []
        writable = []
        calls = []
        for name in names:
            size = 3 if name == "z" else 2
            inputs.append(f"{name}_src: pld.DistributedTensor[[1, 64], pl.BF16]")
            writable += [
                f"{name}_dst: pl.InOut[pld.DistributedTensor[[{size}, 64], pl.BF16]]",
                f"{name}_sig: pl.InOut[pld.DistributedTensor[[{size}, 1], pl.INT32]]",
            ]
            signal = "b_sig" if bad_signal and rank == 1 and name == "a" else f"{name}_sig"
            if missing_rank and rank == 2 and name == "z":
                continue
            engine = "CCU_MS" if mixed_modes and name == "b" else "CCU_SCHED"
            calls.append(
                f"{name}_dst = pld.tensor.allgather({name}_src, {name}_dst, {signal}, "
                f"engine=pld.CommEngine.{engine})"
            )
        functions.append(
            "    @pl.function(type=pl.FunctionType.Orchestration)\n"
            f"    def chip{rank}(self, "
            + ", ".join(inputs + writable)
            + "):\n        "
            + "\n        ".join(calls)
        )
    host = []
    for name in sorted({name for names in groups.values() for name in names}):
        size = 3 if name == "z" else 2
        for role, rows, width, dtype, itemsize in (
            ("src", 1, 64, "BF16", 2),
            ("dst", size, 64, "BF16", 2),
            ("sig", size, 1, "INT32", 4),
        ):
            host += [
                f"{name}_{role}_buf = pld.alloc_window_buffer({rows * width * itemsize})",
            ]
    for rank, names in groups.items():
        for name in names:
            size = 3 if name == "z" else 2
            for role, rows, width, dtype in (
                ("src", 1, 64, "BF16"),
                ("dst", size, 64, "BF16"),
                ("sig", size, 1, "INT32"),
            ):
                host.append(
                    f"{name}_{role}_{rank} = pld.window({name}_{role}_buf, "
                    f"[{rows}, {width}], dtype=pl.{dtype})"
                )
        args = [f"{name}_src_{rank}" for name in names]
        args.extend(f"{name}_{role}_{rank}" for name in names for role in ("dst", "sig"))
        if submit:
            host.append(f"task{rank} = pl.submit(self.chip{rank}, " + ", ".join(args) + f", device={rank})")
        else:
            host.append(f"self.chip{rank}(" + ", ".join(args) + f", device={rank})")
    functions.append(
        "    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)\n"
        "    def host(self):\n        " + "\n        ".join(host)
    )
    return pl.parse_program("@pl.program\nclass Overlap:\n" + "\n\n".join(functions))


def _compile(program, output):
    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
        ir.compile(
            program,
            output_dir=str(output),
            backend_type=BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=True,
            distributed_config=DistributedConfig(device_ids=[0, 1, 2], num_sub_workers=0),
        )


def test_mixed_ccu_modes_split_domains_with_the_same_workers(tmp_path):
    _compile(overlapping_domains(mixed_modes=True), tmp_path)
    host = (tmp_path / "orchestration/host_orch.py").read_text()
    tree = ast.parse(host)
    modes = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)):
            continue
        spec = node.value
        if not (
            isinstance(spec, ast.Call)
            and isinstance(spec.func, ast.Attribute)
            and spec.func.attr == "get_or_allocate_domain"
        ):
            continue
        engines = next(kw.value for kw in spec.keywords if kw.arg == "workspace_engines")
        assert isinstance(engines, ast.Call)
        ccu = next(kw.value for kw in engines.keywords if kw.arg == "ccu")
        assert isinstance(ccu, ast.Call)
        mode = next(kw.value for kw in ccu.keywords if kw.arg == "mode")
        assert isinstance(mode, ast.Constant)
        modes[node.targets[0].id] = mode.value
    assert sorted(modes.values()) == ["ms", "sched"]

    registers = {
        (node.func.value.id, tuple(ast.literal_eval(kw.value) for kw in node.keywords))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get_or_register_ccu"
        and isinstance(node.func.value, ast.Name)
    }
    assert {(modes[domain], ccu_id, worker) for domain, (ccu_id, worker) in registers} == {
        ("sched", 0, 0),
        ("sched", 0, 1),
        ("ms", 1, 0),
        ("ms", 1, 1),
    }
    assert [
        (rank, chip, sorted(modes[domain] for domain in domains))
        for rank, chip, domains in _assert_local_bindings(host)
    ] == [
        (0, "chip0", ["ms", "sched"]),
        (1, "chip1", ["ms", "sched"]),
    ]
    for chip in ("chip0", "chip1"):
        root = tmp_path / "next_levels" / chip
        for ccu_id, mode in enumerate(("sched", "ms")):
            header = f"allgather_schedule_{mode}.hpp"
            assert f'#include "{header}"' in (root / f"ccu/module_{ccu_id}.cpp").read_text()
            (wrapper,) = (root / "kernels/aiv").glob(f"*allgather*_{mode}.cpp")
            source = wrapper.read_text()
            assert f'../../ccu/{header}"' in source
            assert f"ccu_id = {ccu_id};" in source


def test_mixed_ccu_modes_reject_a_shared_window(tmp_path):
    with pytest.raises(ValueError, match="cannot combine CCU_SCHED and CCU_MS"):
        _compile(overlapping_domains(mixed_modes=True, bad_signal=True), tmp_path)


def _lower_to_ccu_wrappers(program):
    """Expose generated definitions before the domain passes bind them to callers."""
    manager = PassManager.get_strategy(OptimizationStrategy.Default)
    boundary = manager.pass_names.index("LowerL2TensorCollectives") + 1
    prefix = passes.PassPipeline()
    for transform in manager.passes[:boundary]:
        prefix.add_pass(transform)
    return prefix.run(program), manager.passes[boundary:]


def _generate_ccu_variant(program, remaining_passes, output_dir):
    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
        for transform in remaining_passes:
            program = transform(program)
    return generate(program, str(output_dir), skip_ptoas=True)


def _assert_local_bindings(source, *, group_enabled=False):
    """Evaluate only rank/handle routing in generated HOST code, without runtime."""
    submitted = []

    def value(expr, env):
        if isinstance(expr, ast.Constant):
            return expr.value
        if isinstance(expr, ast.Name):
            return env.get(expr.id, ast.dump(expr))
        if isinstance(expr, ast.List):
            return [value(item, env) for item in expr.elts]
        if isinstance(expr, ast.Tuple):
            return tuple(value(item, env) for item in expr.elts)
        if isinstance(expr, ast.Dict):
            return {value(k, env): value(v, env) for k, v in zip(expr.keys, expr.values, strict=True)}
        if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
            if expr.value.id == "callables":
                return value(expr.slice, env)
            if expr.value.id in env:
                return env[expr.value.id][value(expr.slice, env)]
        if isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name):
            if expr.func.id == "range":
                return range(*(value(arg, env) for arg in expr.args))
            if expr.func.id == "list":
                return list(value(expr.args[0], env))
        if isinstance(expr, ast.IfExp):
            assert isinstance(expr.test, ast.Call) and isinstance(expr.test.func, ast.Name)
            assert expr.test.func.id == "_can_group_chip_dispatch"
            return value(expr.body if group_enabled else expr.orelse, env)
        return ast.dump(expr)

    def record(worker, callee, registrations):
        assert isinstance(registrations, list) and registrations
        for rank, chip, _domain in registrations:
            assert (rank, chip) == (worker, callee)
        submitted.append((worker, callee, [domain for _, _, domain in registrations]))

    def check_call(call, env):
        if not isinstance(call, ast.Call):
            return
        if isinstance(call.func, ast.Name) and call.func.id == "_submit_chip":
            bindings = next(kw.value for kw in call.keywords if kw.arg == "ccu_bindings")
            record(value(call.args[4], env), value(call.args[1], env), value(bindings, env))
        elif isinstance(call.func, ast.Name) and call.func.id == "_submit_chip_group":
            workers = value(next(kw.value for kw in call.keywords if kw.arg == "workers"), env)
            members = value(call.args[2], env)
            assert isinstance(workers, list) and isinstance(members, list)
            callee = value(call.args[1], env)
            for worker, (_, registrations) in zip(workers, members, strict=True):
                record(worker, callee, registrations)
        elif isinstance(call.func, ast.Attribute) and call.func.attr == "append":
            target = value(call.func.value, env)
            assert isinstance(target, list)
            target.append(value(call.args[0], env))

    def execute(stmts, env):
        for stmt in stmts:
            if isinstance(stmt, ast.FunctionDef):
                execute(stmt.body, env)
            elif isinstance(stmt, ast.For):
                ranks = value(stmt.iter, env)
                assert isinstance(ranks, range) and isinstance(stmt.target, ast.Name)
                for rank in ranks:
                    env[stmt.target.id] = rank
                    execute(stmt.body, env)
            elif isinstance(stmt, ast.If):
                condition = stmt.test
                assert isinstance(condition, ast.Compare)
                left, right = value(condition.left, env), value(condition.comparators[0], env)
                op = condition.ops[0]
                if isinstance(op, ast.Is):
                    take_branch = left is right
                elif isinstance(op, ast.IsNot):
                    take_branch = left is not right
                else:
                    assert isinstance(op, ast.Eq)
                    take_branch = left == right
                execute(stmt.body if take_branch else stmt.orelse, env)
            elif isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Tuple):
                if isinstance(stmt.value, ast.Tuple):
                    # Control-flow results are assigned together. Read each
                    # source before changing any of the destination bindings.
                    env.update(
                        {
                            target.id: value(expr, env)
                            for target, expr in zip(stmt.targets[0].elts, stmt.value.elts, strict=True)
                            if isinstance(target, ast.Name) and isinstance(expr, (ast.Name, ast.Constant))
                        }
                    )
            elif isinstance(stmt, ast.Assign) and isinstance(stmt.targets[0], ast.Name):
                expr = stmt.value
                if (
                    isinstance(expr, ast.Call)
                    and isinstance(expr.func, ast.Attribute)
                    and expr.func.attr == "get_or_register_ccu"
                ):
                    worker = next(kw.value for kw in expr.keywords if kw.arg == "worker")
                    assert isinstance(expr.func.value, ast.Name)
                    env[stmt.targets[0].id] = (
                        value(worker, env),
                        value(expr.args[0], env),
                        expr.func.value.id,
                    )
                elif isinstance(expr, (ast.Name, ast.Constant, ast.Dict, ast.IfExp)) or (
                    isinstance(expr, ast.Call) and isinstance(expr.func, ast.Name) and expr.func.id == "range"
                ):
                    env[stmt.targets[0].id] = value(expr, env)
                check_call(expr, env)
            elif isinstance(stmt, ast.Expr):
                check_call(stmt.value, env)

    execute(ast.parse(source).body, {"_keep": []})
    assert submitted
    return submitted


@pytest.mark.parametrize("submit", [False, True])
def test_overlapping_domains_codegen(tmp_path, submit):
    _compile(overlapping_domains(submit=submit), tmp_path)
    host = (tmp_path / "orchestration/host_orch.py").read_text()
    ast.parse(host)
    assert host.count(".get_or_register_ccu(") == 7
    assert host.count("ccu_bindings=[") == 3
    assert "members=[0, 1]" in host
    assert "members=[1, 2]" in host
    assert "members=[0, 1, 2]" in host
    assert "ccu_bindings=[_ccu_registration_0, _ccu_registration_1]" in host
    assert "ccu_bindings=[_ccu_registration_2, _ccu_registration_3, _ccu_registration_4]" in host
    assert "ccu_bindings=[_ccu_registration_5, _ccu_registration_6]" in host
    assert host.rindex(".get_or_register_ccu(") < host.index("_submit_chip(")
    _assert_local_bindings(host)
    for chip in ("chip0", "chip1", "chip2"):
        root = tmp_path / "next_levels" / chip
        modules = list((root / "ccu").glob("module_*.cpp"))
        assert len(modules) == 2
        config = (root / "kernel_config.py").read_text()
        assert "CCU_DOMAIN_ABI_VERSION = 2" in config
        assert "CCU_RUNTIME_SUPPORTED = True" in config
        for wrapper in (root / "kernels/aiv").glob("*.cpp"):
            source = wrapper.read_text()
            assert "CommContext *>(args[4])" in source
            assert "get_chip_ccu_execution" not in source
            assert "binding slot" not in source
            assert "submit_ccu_mission(ctx, comm, ccu_id, call_args)" in source
            assert "PeerRank" not in source


def _overlapping_rank_loops(*, include_second=True):
    other_allocations = ""
    if include_second:
        other_allocations = """        b_src_buf = pld.alloc_window_buffer(128)
        b_dst_buf = pld.alloc_window_buffer(256)
        b_sig_buf = pld.alloc_window_buffer(8)
"""
    program = f"""
@pl.program
class Shared:
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, src: pld.DistributedTensor[[1, 64], pl.BF16],
             dst: pl.InOut[pld.DistributedTensor[[2, 64], pl.BF16]],
             sig: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]]
    ):
        pld.tensor.allgather(src, dst, sig, engine=pld.CommEngine.CCU_SCHED)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self):
        a_src_buf = pld.alloc_window_buffer(128)
        a_dst_buf = pld.alloc_window_buffer(256)
        a_sig_buf = pld.alloc_window_buffer(8)
{other_allocations}        for r in pl.range(2):
            a_src = pld.window(a_src_buf, [1, 64], dtype=pl.BF16)
            a_dst = pld.window(a_dst_buf, [2, 64], dtype=pl.BF16)
            a_sig = pld.window(a_sig_buf, [2, 1], dtype=pl.INT32)
            self.chip(a_src, a_dst, a_sig, device=r)
"""
    if include_second:
        program += """
        for r in pl.range(1, 3):
            b_src = pld.window(b_src_buf, [1, 64], dtype=pl.BF16)
            b_dst = pld.window(b_dst_buf, [2, 64], dtype=pl.BF16)
            b_sig = pld.window(b_sig_buf, [2, 1], dtype=pl.INT32)
            self.chip(b_src, b_dst, b_sig, device=r)
"""
    return pl.parse_program(program)


def test_same_callable_binds_different_domains(tmp_path):
    _compile(_overlapping_rank_loops(), tmp_path)
    host = (tmp_path / "orchestration/host_orch.py").read_text()
    assert host.count('.get_or_register_ccu(callables["chip"], ccu_id=0, worker=') == 4
    submissions = _assert_local_bindings(host)
    assert "_submit_chip_group(" not in host
    # Rank 1 occurs in both domains. Its second dispatch needs the registration
    # from the second domain even though its logical worker and callable match.
    assert [rank for rank, _, _ in submissions] == [0, 1, 1, 2]
    domains = [handles for _, _, handles in submissions]
    assert domains[0] == domains[1] != domains[2] == domains[3]
    assert host.rindex(".get_or_register_ccu(") < host.index("_submit_chip(")
    assert len(list((tmp_path / "next_levels/chip/ccu").glob("module_*.cpp"))) == 1


def test_isolated_ccu_group_keeps_rank_bindings(tmp_path):
    _compile(_overlapping_rank_loops(include_second=False), tmp_path)
    host = (tmp_path / "orchestration/host_orch.py").read_text()
    assert host.count("_submit_chip_group(") == 1
    submissions = _assert_local_bindings(host)
    assert [rank for rank, _, _ in submissions] == [0, 1]
    assert _assert_local_bindings(host, group_enabled=True) == submissions


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(
    "invalid,reason",
    [
        ("missing_worker", "match the required callable"),
        ("extra_worker", "worker not reached"),
        ("wrong_domain", "match the required callable"),
        ("mixed", "cannot mix direct and worker-indexed"),
    ],
)
def test_reject_invalid_worker_binding_table(ascend_backend, invalid, reason):
    materialize = passes.materialize_comm_domain_scopes()
    normalized = passes.normalize_return_order()(passes.convert_to_ssa()(_overlapping_rank_loops()))
    program = materialize(passes.lower_l2_tensor_collectives()(normalized))

    class InvalidTable(ir.IRMutator):
        def __init__(self):
            super().__init__()
            self.registrations = {}
            self.edited = False

        def visit_assign_stmt(self, op):
            call = op.value
            if isinstance(call, ir.Call) and call.op.name == ir.get_op("pld.system.register_ccu").name:
                worker = call.attrs["worker"].value
                self.registrations.setdefault(worker, []).append(op.var)
            return super().visit_assign_stmt(op)

        def visit_call(self, op):
            if "ccu_bindings_by_worker" not in op.attrs or self.edited:
                return super().visit_call(op)
            self.edited = True
            attrs = dict(op.attrs)
            rows = list(attrs["ccu_bindings_by_worker"])
            if invalid == "missing_worker":
                rows.pop()
            elif invalid == "extra_worker":
                rows.extend(self.registrations[2])
            elif invalid == "wrong_domain":
                # Both domains registered logical worker 1 for the same chip.
                # The second registration belongs only to the second loop.
                rows[1] = self.registrations[1][1]
            else:
                attrs["ccu_bindings"] = rows[:1]
            attrs["ccu_bindings_by_worker"] = rows
            return ir.Call(op.op, op.args, op.kwargs, attrs, op.type, op.span)

    with pytest.raises((ValueError, RuntimeError, Error), match=reason):
        materialize(InvalidTable().visit_program(program))


def test_ccu_operands_require_one_domain(tmp_path):
    with pytest.raises((ValueError, RuntimeError, Error), match="same communication domain"):
        _compile(overlapping_domains(bad_signal=True), tmp_path)


@pytest.mark.parametrize("option", ["missing_rank", "cyclic_order"])
def test_domain_binding_is_independent_of_peer_control_flow(tmp_path, option):
    _compile(overlapping_domains(**{option: True}), tmp_path)
    _assert_local_bindings((tmp_path / "orchestration/host_orch.py").read_text())


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_materialized_registration_roundtrip_and_validation(ascend_backend):
    program = passes.lower_l2_tensor_collectives()(passes.convert_to_ssa()(overlapping_domains()))
    program = passes.materialize_comm_domain_scopes()(program)
    ir.assert_structural_equal(program, ir.deserialize(ir.serialize(program)))
    text = ir.python_print(program)
    ir.assert_structural_equal(program, pl.parse_program(text))
    ir.assert_structural_equal(program, passes.materialize_comm_domain_scopes()(program))
    assert "pl._dump.CcuRegistration" in text
    assert text.count('"pld.system.register_ccu"') == 7
    assert "ccu_shared_context" not in text
    assert "ccu_uses" not in text
    assert "ccu_slot" not in text

    class BreakSymbol(ir.IRMutator):
        def visit_call(self, op):
            if op.op.name == ir.get_op("pld.system.register_ccu").name:
                return ir.Call(op.op, op.args, {"callee": "missing"}, op.attrs, op.type, op.span)
            return super().visit_call(op)

    with pytest.raises((ValueError, RuntimeError, Error), match="CCU (function|callee)"):
        passes.materialize_comm_domain_scopes()(BreakSymbol().visit_program(program))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_reject_mismatched_registration_binding(ascend_backend):
    program = passes.lower_l2_tensor_collectives()(passes.convert_to_ssa()(overlapping_domains()))
    program = passes.materialize_comm_domain_scopes()(program)

    class BreakBinding(ir.IRMutator):
        def visit_call(self, op):
            if op.op.name == "chip1":
                attrs = dict(op.attrs)
                bindings = list(attrs["ccu_bindings"])
                bindings[1] = bindings[0]
                attrs["ccu_bindings"] = bindings
                return ir.Call(op.op, op.args, op.kwargs, attrs, op.type, op.span)
            return super().visit_call(op)

    with pytest.raises(
        (ValueError, RuntimeError, Error), match="match the required callable, domain and definition"
    ):
        passes.materialize_comm_domain_scopes()(BreakBinding().visit_program(program))


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("error", ["missing_device", "outside_domain", "wrong_device", "other_rank_handle"])
def test_reject_invalid_registration_device(ascend_backend, error):
    program = passes.materialize_comm_domain_scopes()(
        passes.lower_l2_tensor_collectives()(passes.convert_to_ssa()(overlapping_domains()))
    )

    class BreakDevice(ir.IRMutator):
        def __init__(self):
            super().__init__()
            self.rank0_handle = None

        def visit_call(self, op):
            if op.op.name == ir.get_op("pld.system.register_ccu").name and error != "other_rank_handle":
                attrs = dict(op.attrs)
                if attrs["worker"].value == 0:
                    if error == "missing_device":
                        del attrs["worker"]
                    else:
                        attrs["worker"] = ir.ConstInt(
                            9 if error == "outside_domain" else 1, pl.INDEX, op.span
                        )
                    return ir.Call(op.op, op.args, op.kwargs, attrs, op.type, op.span)
            if op.op.name == "chip0":
                self.rank0_handle = op.attrs["ccu_bindings"][0]
            if op.op.name == "chip1" and error == "other_rank_handle":
                attrs = dict(op.attrs)
                bindings = list(attrs["ccu_bindings"])
                bindings[0] = self.rank0_handle
                attrs["ccu_bindings"] = bindings
                return ir.Call(op.op, op.args, op.kwargs, attrs, op.type, op.span)
            return super().visit_call(op)

    message = {
        "missing_device": "explicit device",
        "outside_domain": "outside the registration domain",
        "wrong_device": "same device",
        "other_rank_handle": "same device",
    }[error]
    with pytest.raises((ValueError, RuntimeError, Error), match=message):
        passes.materialize_comm_domain_scopes()(BreakDevice().visit_program(program))


def test_registration_resolves_callable_local_definition_ids(tmp_path):
    _compile(overlapping_domains(two_domains=True), tmp_path)
    host = (tmp_path / "orchestration/host_orch.py").read_text()
    _assert_local_bindings(host)
    assert host.count(".get_or_register_ccu(") == 5
    assert '.get_or_register_ccu(callables["chip0"], ccu_id=0, worker=0)' in host
    for rank in (1, 2):
        assert f'.get_or_register_ccu(callables["chip{rank}"], ccu_id=1, worker={rank})' in host
    root = tmp_path / "next_levels"
    assert "kRanks = 3" in (root / "chip0/ccu/module_0.cpp").read_text()
    assert "kRanks = 3" in (root / "chip1/ccu/module_1.cpp").read_text()
    assert "kRanks = 3" in (root / "chip2/ccu/module_1.cpp").read_text()
    for chip, expected_id in (("chip0", 0), ("chip1", 1), ("chip2", 1)):
        wrapper = next((root / chip / "kernels/aiv").glob("*bf16_p3*.cpp"))
        assert f"constexpr uint32_t ccu_id = {expected_id};" in wrapper.read_text()


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_distinct_rank_local_definition_symbols(tmp_path, ascend_backend):
    program, remaining = _lower_to_ccu_wrappers(overlapping_domains())
    functions = {func.name: func for func in program.functions.values()}
    definition = next(
        func
        for func in functions.values()
        if func.func_type == ir.FunctionType.CCU and "nranks_cpp=3" in func.attrs["builtin_template_vars"]
    )
    wrapper = next(
        func
        for func in functions.values()
        if func.func_type == ir.FunctionType.AIV and "bf16_p3" in func.name
    )
    span = definition.span
    params = [ir.Var(param.name_hint, param.type, span) for param in definition.params]
    local_definition = ir.Function(
        "rank2_native",
        list(zip(params, definition.param_directions, strict=True)),
        definition.return_types,
        ir.ReturnStmt([params[1]], span),
        span,
        type=ir.FunctionType.CCU,
        attrs={
            **definition.attrs,
            "builtin_template_vars": ",".join(reversed(definition.attrs["builtin_template_vars"].split(","))),
        },
    )
    params = [ir.Var(param.name_hint, param.type, span) for param in wrapper.params]
    result = ir.Var("result", params[1].type, span)
    call = ir.Call(ir.GlobalVar(local_definition.name), params[:2], {}, {}, result.type, span)
    local_wrapper = ir.Function(
        "rank2_wrapper",
        list(zip(params, wrapper.param_directions, strict=True)),
        wrapper.return_types,
        ir.SeqStmts([ir.EvalStmt(call, span), ir.ReturnStmt([params[1]], span)], span),
        span,
        type=ir.FunctionType.AIV,
        attrs=wrapper.attrs,
    )

    class ReplaceWrapper(ir.IRMutator):
        def visit_call(self, op):
            if op.op.name == wrapper.name:
                return ir.Call(
                    ir.GlobalVar(local_wrapper.name), op.args, op.kwargs, op.attrs, op.type, op.span
                )
            return super().visit_call(op)

    functions["chip2"] = ReplaceWrapper().visit_function(functions["chip2"])
    program = ir.Program([*functions.values(), local_definition, local_wrapper], program.name, program.span)
    files = _generate_ccu_variant(program, remaining, tmp_path)
    host = files["orchestration/host_orch.py"]
    assert host.count(".get_or_register_ccu(") == 7
    _assert_local_bindings(host)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_binding_sequence_has_no_positional_identity(ascend_backend):
    program = passes.materialize_comm_domain_scopes()(
        passes.lower_l2_tensor_collectives()(passes.convert_to_ssa()(overlapping_domains()))
    )

    class Reorder(ir.IRMutator):
        def visit_call(self, op):
            if "ccu_bindings" in op.attrs:
                attrs = dict(op.attrs)
                refs = list(reversed(attrs["ccu_bindings"]))
                attrs["ccu_bindings"] = refs + refs[:1]
                return ir.Call(op.op, op.args, op.kwargs, attrs, op.type, op.span)
            return super().visit_call(op)

    reordered = Reorder().visit_program(program)
    ir.assert_structural_equal(reordered, passes.materialize_comm_domain_scopes()(reordered))


def _rank_loop_program(
    *, submit=False, two_callables=False, repeat_callable=False, fixed_workers=False, conditional=False
):
    dispatch = (
        "(dst, sig), task = pl.submit(self.chip, src, dst, sig, device=r)"
        if submit
        else "dst, sig = self.chip(src, dst, sig, device=r)"
    )
    if conditional:
        dispatch = (
            "if r == 1:\n"
            "                self.chip(src, dst, sig, device=r)\n"
            "            else:\n"
            "                self.other(src, dst, sig, device=r)\n"
            "            dst = pld.window(dst_buf, [2, 64], dtype=pl.BF16)\n"
            "            sig = pld.window(sig_buf, [2, 1], dtype=pl.INT32)\n"
            "            self.chip(src, dst, sig, device=r)"
        )
    other = (
        "\n            sig = pld.window(sig_buf, [2, 1], dtype=pl.INT32)"
        "\n            dst = pld.window(dst_buf, [2, 64], dtype=pl.BF16)"
        "\n            self.other(src, dst, sig, device=r)"
        if two_callables
        else ""
    )
    loop = f"""
        for r in pl.range(2):
            src = pld.window(src_buf, [1, 64], dtype=pl.BF16)
            dst = pld.window(dst_buf, [2, 64], dtype=pl.BF16)
            sig = pld.window(sig_buf, [2, 1], dtype=pl.INT32)
            {dispatch}{other}
"""
    if fixed_workers:
        loop = loop.replace("device=r", "device=0") + loop.replace("device=r", "device=1")
    source = f"""
@pl.program
class RankLoop:
    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, src: pld.DistributedTensor[[1, 64], pl.BF16],
             dst: pl.InOut[pld.DistributedTensor[[2, 64], pl.BF16]],
             sig: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]]
    ) -> tuple[pld.DistributedTensor[[2, 64], pl.BF16], pld.DistributedTensor[[2, 1], pl.INT32]]:
        dst = pld.tensor.allgather(src, dst, sig, engine=pld.CommEngine.CCU_SCHED)
        return dst, sig

    @pl.function(type=pl.FunctionType.Orchestration)
    def other(self, src: pld.DistributedTensor[[1, 64], pl.BF16],
              dst: pl.InOut[pld.DistributedTensor[[2, 64], pl.BF16]],
              sig: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]]
    ) -> tuple[pld.DistributedTensor[[2, 64], pl.BF16], pld.DistributedTensor[[2, 1], pl.INT32]]:
        dst = pld.tensor.allgather(src, dst, sig, engine=pld.CommEngine.CCU_SCHED)
        return dst, sig

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self):
        src_buf = pld.alloc_window_buffer(128)
        dst_buf = pld.alloc_window_buffer(256)
        sig_buf = pld.alloc_window_buffer(8)
{loop}
"""
    if repeat_callable:
        source = source.replace("self.other(", "self.chip(")
    return pl.parse_program(source)


@pytest.mark.parametrize("submit", [False, True])
def test_rank_loop_is_preserved_and_registrations_precede_tasks(tmp_path, submit):
    _compile(_rank_loop_program(submit=submit), tmp_path)
    source = (tmp_path / "orchestration/host_orch.py").read_text()
    tree = ast.parse(source)
    (loop,) = [node for node in ast.walk(tree) if isinstance(node, ast.For)]
    (table,) = [
        node for node in ast.walk(tree) if isinstance(node, ast.Assign) and isinstance(node.value, ast.Dict)
    ]
    assert isinstance(table.targets[0], ast.Name)
    assert isinstance(table.value, ast.Dict)
    assert [k.value for k in table.value.keys if isinstance(k, ast.Constant)] == [0, 1]
    assert not any(isinstance(node, (ast.If, ast.IfExp)) for node in ast.walk(loop))
    (lookup,) = [
        node.value for node in ast.walk(loop) if isinstance(node, ast.keyword) and node.arg == "ccu_bindings"
    ]
    assert isinstance(lookup, ast.Subscript) and isinstance(lookup.value, ast.Name)
    assert lookup.value.id == table.targets[0].id
    assert isinstance(lookup.slice, ast.Name) and isinstance(loop.target, ast.Name)
    assert lookup.slice.id == loop.target.id
    registrations = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "get_or_register_ccu"
    ]
    assert len(registrations) == 2
    assert max(node.lineno for node in registrations) < table.lineno < loop.lineno
    assert [rank for rank, _, _ in _assert_local_bindings(source)] == [0, 1]


def test_rank_loop_keeps_user_conditional_dispatch(tmp_path):
    _compile(_rank_loop_program(conditional=True), tmp_path)
    host = (tmp_path / "orchestration/host_orch.py").read_text()
    # The rank predicate chooses a different callable in each branch. The third
    # call always runs and must select a local handle for either logical worker.
    (branch,) = [node for node in ast.walk(ast.parse(host)) if isinstance(node, ast.If)]
    assert branch.orelse
    assert [(rank, chip) for rank, chip, _ in _assert_local_bindings(host)] == [
        (0, "other"),
        (0, "chip"),
        (1, "chip"),
        (1, "chip"),
    ]


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("shared", "same_module"), [(False, False), (True, False), (True, True)])
def test_each_dispatch_uses_its_callable_local_definition_ids(tmp_path, ascend_backend, shared, same_module):
    # Independent submissions may bind different definitions to ID 0, or the
    # same definition to different IDs. No registration crosses the calls.
    program, remaining = _lower_to_ccu_wrappers(_rank_loop_program(two_callables=True))
    functions = {func.name: func for func in program.functions.values()}
    definition = next(f for f in functions.values() if f.func_type == ir.FunctionType.CCU)
    wrapper = next(f for f in functions.values() if f.func_type == ir.FunctionType.AIV)
    span = program.span
    attrs = dict(definition.attrs)
    if not same_module:
        attrs["builtin_template_vars"] = "dtype_cpp=bfloat16_t,fixture_variant=a,nranks_cpp=2"
    native = ir.Function(
        "other_native",
        list(zip(definition.params, definition.param_directions, strict=True)),
        definition.return_types,
        definition.body,
        span,
        type=ir.FunctionType.CCU,
        attrs=attrs,
    )
    request = ir.Call(ir.GlobalVar(native.name), wrapper.params[:2], {}, {}, wrapper.params[1].type, span)
    local_wrapper = ir.Function(
        "other_wrapper",
        list(zip(wrapper.params, wrapper.param_directions, strict=True)),
        wrapper.return_types,
        ir.SeqStmts([ir.EvalStmt(request, span), ir.ReturnStmt([*wrapper.params[1:]], span)], span),
        span,
        type=ir.FunctionType.AIV,
        attrs=wrapper.attrs,
    )

    class ChangeCall(ir.IRMutator):
        def visit_assign_stmt(self, op):
            call = op.value
            if isinstance(call, ir.Call) and call.op.name == wrapper.name:
                other = ir.Call(
                    ir.GlobalVar(local_wrapper.name), call.args, call.kwargs, call.attrs, call.type, call.span
                )
                if shared:
                    previous = ir.Var("previous", call.type, op.span)
                    stmts: list[ir.Stmt] = [ir.AssignStmt(previous, other, op.span)]
                    args = list(call.args)
                    for i, name in enumerate(("target", "signal", "order")):
                        value = ir.TupleGetItemExpr(previous, i, op.span)
                        prior = ir.Var(f"prior_{name}", value.type, op.span)
                        args[i + 1] = prior
                        stmts.append(ir.AssignStmt(prior, value, op.span))
                    original = ir.Call(call.op, args, call.kwargs, call.attrs, call.type, call.span)
                    stmts.append(ir.AssignStmt(op.var, original, op.span))
                    return ir.SeqStmts(stmts, op.span)
                return ir.AssignStmt(op.var, other, op.span)
            return super().visit_assign_stmt(op)

    functions["other"] = ChangeCall().visit_function(functions["other"])
    program = ir.Program([*functions.values(), native, local_wrapper], program.name, span)
    files = _generate_ccu_variant(program, remaining, tmp_path)
    host = files["orchestration/host_orch.py"]
    _assert_local_bindings(host)
    assert host.count(".get_or_register_ccu(") == (6 if shared and not same_module else 4)
    assert host.rindex(".get_or_register_ccu(") < host.index("_submit_chip(")
    for rank in range(2):
        assert f'callables["chip"], ccu_id=0, worker={rank})' in host
        assert f'callables["other"], ccu_id=0, worker={rank})' in host
        if shared and not same_module:
            assert f'callables["other"], ccu_id=1, worker={rank})' in host
    if shared:
        # The second callable reuses ID 0 only for an identical specialization.
        for name, expected in (("chip", 0), ("other", 0 if same_module else 1)):
            source = files[f"next_levels/{name}/kernels/aiv/{wrapper.name}.cpp"]
            assert f"constexpr uint32_t ccu_id = {expected};" in source


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_registration_cannot_be_interleaved_with_rank_submissions(ascend_backend):
    program = passes.materialize_comm_domain_scopes()(
        passes.lower_l2_tensor_collectives()(
            passes.normalize_return_order()(passes.convert_to_ssa()(_rank_loop_program()))
        )
    )

    ir.assert_structural_equal(program, ir.deserialize(ir.serialize(program)))
    ir.assert_structural_equal(program, pl.parse_program(ir.python_print(program)))
    ir.assert_structural_equal(program, passes.materialize_comm_domain_scopes()(program))

    class MoveRegistration(ir.IRMutator):
        def __init__(self):
            super().__init__()
            self.registration = None

        def visit_assign_stmt(self, op):
            if (
                self.registration is None
                and isinstance(op.value, ir.Call)
                and op.value.op.name == ir.get_op("pld.system.register_ccu").name
            ):
                self.registration = op
                return ir.EvalStmt(ir.ConstInt(0, pl.INT32, op.span), op.span)
            return super().visit_assign_stmt(op)

        def visit_for_stmt(self, op):
            assert self.registration is not None
            return ir.ForStmt(
                op.loop_var,
                op.start,
                op.stop,
                op.step,
                op.iter_args,
                op.body.prepend_stmt(self.registration),
                op.return_vars,
                op.span,
            )

    with pytest.raises((ValueError, RuntimeError, Error), match="precede the first task submission"):
        passes.materialize_comm_domain_scopes()(MoveRegistration().visit_program(program))


@pytest.mark.parametrize("same_callable", [False, True])
def test_registration_is_reused_only_for_the_same_callable(tmp_path, same_callable):
    _compile(_rank_loop_program(two_callables=True, repeat_callable=same_callable), tmp_path)
    source = (tmp_path / "orchestration/host_orch.py").read_text()
    assert source.count(".get_or_register_ccu(") == (2 if same_callable else 4)
    submissions = _assert_local_bindings(source)
    assert [(rank, chip) for rank, chip, _ in submissions] == [
        (rank, chip) for rank in range(2) for chip in ("chip", "chip" if same_callable else "other")
    ]
    assert source.rindex(".get_or_register_ccu(") < source.index("_submit_chip(")
    for chip in ("chip",) if same_callable else ("chip", "other"):
        wrapper = next((tmp_path / "next_levels" / chip / "kernels/aiv").glob("*bf16_p2*.cpp"))
        assert "constexpr uint32_t ccu_id = 0;" in wrapper.read_text()


def test_loop_revisiting_a_constant_worker_uses_one_handle(tmp_path):
    _compile(_rank_loop_program(fixed_workers=True), tmp_path)
    host = (tmp_path / "orchestration/host_orch.py").read_text()
    assert host.count(".get_or_register_ccu(") == 2
    calls = [
        node
        for node in ast.walk(ast.parse(host))
        if isinstance(node, ast.keyword) and node.arg == "ccu_bindings"
    ]
    assert len(calls) == 2
    assert all(isinstance(kw.value, ast.List) and len(kw.value.elts) == 1 for kw in calls)
    assert not any(isinstance(node, (ast.Dict, ast.If)) for node in ast.walk(ast.parse(host)))
    assert [rank for rank, _, _ in _assert_local_bindings(host)] == [0, 0, 1, 1]


@pytest.mark.parametrize("element", [0, 1])
def test_ccu_target_from_single_tuple_result(tmp_path, element):
    window_type = "pld.DistributedTensor[[2, 64], pl.BF16]"
    program = pl.parse_program(f"""
@pl.program
class Case:
    @pl.function(type=pl.FunctionType.InCore)
    def pair(self, other: pl.InOut[{window_type}],
             target: pl.InOut[{window_type}]) -> pl.Tuple[{window_type}, {window_type}]:
        packed = (other, target)
        return packed

    @pl.function(type=pl.FunctionType.Orchestration)
    def chip(self, src: pld.DistributedTensor[[1, 64], pl.BF16], other: pl.InOut[{window_type}],
             dst: pl.InOut[{window_type}], sig: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]]):
        packed = self.pair(other, dst)
        selected = packed[{element}]
        pld.tensor.allgather(src, selected, sig, engine=pld.CommEngine.CCU_SCHED)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self):
        ps = pld.alloc_window_buffer(128)
        pa = pld.alloc_window_buffer(256)
        pb = pld.alloc_window_buffer(256)
        pf = pld.alloc_window_buffer(8)
        for r in pl.range(2):
            src = pld.window(ps, [1, 64], dtype=pl.BF16)
            dst = pld.window(pa, [2, 64], dtype=pl.BF16)
            sig = pld.window(pf, [2, 1], dtype=pl.INT32)
            other = pld.window(pb, [2, 64], dtype=pl.BF16)
            self.chip(src, other, dst, sig, device=r)
""")
    _compile(program, tmp_path)
    host = (tmp_path / "orchestration/host_orch.py").read_text()
    assert host.count(".get_or_register_ccu(") == 2
    [orch] = (tmp_path / "next_levels/chip/orchestration").glob("*.cpp")
    task = orch.read_text().split(".add_input(ext_src);")[-1]
    target = ("other", "dst")[element]
    assert f".add_inout(ext_{target});" in task
    assert f".add_scalar({target}_ctx);" in task


def test_unused_ccu_callable_allows_unrelated_conditional_allocation(tmp_path):
    program = pl.parse_program("""
@pl.program
class Conditional:
    @pl.function(type=pl.FunctionType.Orchestration)
    def ordinary(self, x: pld.DistributedTensor[[1, 64], pl.BF16]):
        return

    @pl.function(type=pl.FunctionType.Orchestration)
    def unused_ccu(self, src: pld.DistributedTensor[[1, 64], pl.BF16],
                   dst: pl.InOut[pld.DistributedTensor[[2, 64], pl.BF16]],
                   sig: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]]):
        pld.tensor.allgather(src, dst, sig, engine=pld.CommEngine.CCU_SCHED)

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, enabled: pl.Scalar[pl.INT32]):
        if enabled > 0:
            p = pld.alloc_window_buffer(128)
            x = pld.window(p, [1, 64], dtype=pl.BF16)
            self.ordinary(x, device=0)
""")
    _compile(program, tmp_path)
    host = (tmp_path / "orchestration/host_orch.py").read_text()
    assert 'callables["ordinary"]' in host
    assert ".get_or_register_ccu(" not in host


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_registration_cannot_name_another_consuming_callable(ascend_backend):
    program = passes.lower_l2_tensor_collectives()(
        passes.normalize_return_order()(passes.convert_to_ssa()(_rank_loop_program(two_callables=True)))
    )
    program = passes.materialize_comm_domain_scopes()(program)

    class ChangeCallable(ir.IRMutator):
        def visit_call(self, op):
            if op.op.name == ir.get_op("pld.system.register_ccu").name and op.kwargs["chip_callee"] == "chip":
                kwargs = dict(op.kwargs)
                kwargs["chip_callee"] = "other"
                return ir.Call(op.op, op.args, kwargs, op.attrs, op.type, op.span)
            return super().visit_call(op)

    # Same native symbol, domain and rank cannot justify taking another call's
    # registration: its callable-local ID may differ after code generation.
    with pytest.raises((ValueError, RuntimeError, Error), match="match the required callable"):
        passes.materialize_comm_domain_scopes()(ChangeCallable().visit_program(program))


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
