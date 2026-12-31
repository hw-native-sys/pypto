# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Text tests for distributed host_orch python codegen.

Covers four orthogonal pieces of the host_orch emit:

1. Generated domains use ``orch.get_or_allocate_domain`` on every Run.
2. DistributedTensor formal → ``add_tensor(__comm_d0.member(rank)
   .buffers["<name>"].tensor(shapes=..., dtype=...), ...)``.
3. Explicit CommCtx scalar:
   ``add_domain_context(__comm_d0, rank)`` placed AFTER all tensor adds,
   in IR-arg order (matching the materialized incore function signature).
4. Each CHIP dispatch forwards its explicit logical worker to orch.submit_next_level.
"""

import ast
import operator
import os
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from importlib import resources
from pathlib import Path
from types import SimpleNamespace

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import codegen, ir
from pypto.backend import BackendType, pto_backend
from pypto.language.parser.diagnostics import ParserTypeError
from pypto.pypto_core import passes  # match the import path used by ut/conftest.py
from pypto.runtime import ExecutionMode
from pypto.runtime.distributed_args import encode_domain_ref

SIZE = 64

# Runtime-only dynamic dims for the #1873 host-orch dynamic-dim recovery tests.
M = pl.dynamic("M")
N = pl.dynamic("N")
NR = pl.dynamic("NR")
NRANKS = 2


@pytest.fixture(autouse=True)
def pass_verification_context(ascend_backend):
    """Override ``ut/conftest.py``'s autouse roundtrip-verification fixture.

    These tests focus on generated host orchestration. The materialization and
    host-collective transform suites separately run whole-program roundtrips.
    The fixture name MUST be ``pass_verification_context`` to shadow the
    conftest's same-named autouse fixture (pytest fixture override semantics).
    """
    with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.BEFORE_AND_AFTER)]):
        yield


def _lower(program, convert_to_ssa=False) -> str:
    """Apply the late host-distributed pipeline, then run distributed codegen directly."""
    if convert_to_ssa:
        program = passes.convert_to_ssa()(program)
    program = passes.synthesize_allreduce_signals()(program)
    program = passes.materialize_comm_domain_scopes()(program)
    program = passes.materialize_dist_tensor_ctx()(program)
    cg = codegen.DistributedCodegen()
    return cg.generate(program)


def _lower_host_collectives(program):
    program = passes.synthesize_allreduce_signals()(program)
    program = passes.materialize_comm_domain_scopes()(program)
    program = passes.lower_host_tensor_collectives()(program)
    program = passes.materialize_dist_tensor_ctx()(program)
    cg = codegen.DistributedCodegen()
    code = cg.generate(program)
    return code, cg


# ---------------------------------------------------------------------------
# HOST tensor op lowering and rejection
# ---------------------------------------------------------------------------


def test_host_orch_rejects_create_tensor_in_while():
    @pl.program
    class Prog:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[4], pl.FP32]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[4], pl.FP32]):
            for (count,) in pl.while_(init_values=(0,)):
                pl.cond(count < 0)
                _tmp = pl.create_tensor([4], dtype=pl.FP32)
                _result = pl.yield_(count + 1)
            # Even an unreachable yield would turn the entire callback into a generator.
            self.chip(x, worker=0)

    with pytest.raises(ValueError, match="top-level.*while-loop"):
        _lower(Prog, convert_to_ssa=True)


def test_host_orch_subworker_returns_caller_output(tmp_path):
    @pl.program
    class Prog:
        @pl.function(level=pl.Level.HOST, role=pl.Role.SubWorker)
        def copy(
            x: pl.Tensor[[M, 4], pl.FP32], dst: pl.Out[pl.Tensor[[M, 4], pl.FP32]]
        ) -> pl.Tensor[[M, 4], pl.FP32]:
            dst[:] = x
            return dst

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            w: pld.DistributedTensor[[4], pl.FP32],
            x: pl.Tensor[[M, 4], pl.FP32],
            dst: pl.Out[pl.Tensor[[M, 4], pl.FP32]],
        ) -> pl.Tensor[[M, 4], pl.FP32]:
            result = self.copy(x, dst)
            return result

    compiled = ir.compile(Prog, output_dir=str(tmp_path), dump_passes=False, skip_ptoas=True)
    code = (compiled.output_dir / "orchestration" / "host_orch.py").read_text()
    assert code.count(".add_tensor(") == 2
    assert '.add_tensor(tensors["dst__ssa_v0"], _TENSOR_OUTPUT_EXISTING)' in code
    assert 'tensors["result__ssa_v0"] = tensors["dst__ssa_v0"]' in code


def test_host_orch_reads_cpu_input_metadata():
    @pl.program
    class Prog:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, lengths: pl.Tensor[[2, 3], pl.INT32]):
            count = pl.read(lengths, [1, 2])
            for token in pl.range(count):
                _step = token + 1

    code = _lower(Prog, convert_to_ssa=True)
    assert 'orch.get_tensor_data(tensors["lengths__ssa_v0"], (1, 2))' in code
    compile(code, "<host_orch>", "exec")
    assert "ImportRegistry" not in code and "torch" not in code
    assert "pypto.runtime" not in code and "simpler_setup" not in code


def test_host_orch_rejects_scalar_read_from_writable_tensor():
    @pl.program
    class Prog:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, signal: pl.InOut[pl.Tensor[[2], pl.INT32]]):
            count = pl.read(signal, [1])
            for token in pl.range(count):
                _step = token + 1

    with pytest.raises(ValueError, match="read-only entry tensor"):
        _lower(Prog, convert_to_ssa=True)


def test_host_orch_tensor_assemble_uses_orchestrator_access():
    @pl.program
    class Prog:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]) -> pl.Tensor[[8, 32], pl.FP32]:
            tmp = pl.create_tensor([4, 16], dtype=pl.FP32)
            out = pl.assemble(out, tmp, [3, 7])
            return out

    code = _lower(Prog, convert_to_ssa=True)

    assert "with orch.host_view(" in code and "__copy_source[__copy_index]" in code
    assert "orch.set_tensor_data(__copy_target, (3 + __copy_index[0], 7 + __copy_index[1])," in code
    assert re.search(r'tensors\["out__ssa_v1"\] = tensors\["out__ssa_v0"\]', code), code
    assert "tensor.assemble(" not in code
    compile(code, "<host_orch>", "exec")


def test_host_orch_tensor_assemble_right_aligns_lower_rank_source():
    @pl.program
    class Prog:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, out: pl.Out[pl.Tensor[[2, 8, 32], pl.FP32]]) -> pl.Tensor[[2, 8, 32], pl.FP32]:
            tmp = pl.create_tensor([4, 16], dtype=pl.FP32)
            out = pl.assemble(out, tmp, [1, 3, 7])
            return out

    code = _lower(Prog, convert_to_ssa=True)

    assert "orch.set_tensor_data(__copy_target, (1, 3 + __copy_index[0], 7 + __copy_index[1])," in code
    compile(code, "<host_orch>", "exec")


def test_host_orch_tensor_assemble_uses_source_valid_shape():
    @pl.program
    class Prog:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]) -> pl.Tensor[[8, 32], pl.FP32]:
            tmp = pl.create_tensor([4, 16], dtype=pl.FP32)
            narrowed = pl.slice(tmp, [4, 16], [0, 0], valid_shape=[3, 9])
            out = pl.assemble(out, narrowed, [2, 5])
            return out

    code = _lower(Prog, convert_to_ssa=True)

    assert 'with orch.host_view(tensors["narrowed__ssa_v0"]) as __copy_source:' in code
    assert "__product(__range(3), __range(9))" in code
    compile(code, "<host_orch>", "exec")


def test_host_orch_atomic_tensor_assemble_is_rejected():
    @pl.program
    class Prog:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, out: pl.Out[pl.Tensor[[8], pl.FP32]]) -> pl.Tensor[[8], pl.FP32]:
            tmp = pl.create_tensor([8], dtype=pl.FP32)
            out = pl.assemble(out, tmp, [0], atomic=pl.AtomicType.Add)
            return out

    with pytest.raises(ValueError, match="only supported inside an InCore function"):
        _lower(Prog, convert_to_ssa=True)


def test_host_orch_unhandled_tensor_op_is_rejected():
    @pl.program
    class Prog:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self) -> pl.Tensor[[8, 32], pl.FP32]:
            tmp = pl.create_tensor([256], dtype=pl.FP32)
            reshaped = pl.reshape(tmp, [8, 32])
            return reshaped

    with pytest.raises(ValueError, match=r"does not support op 'tensor\.reshape'.*host_orch"):
        _lower(Prog, convert_to_ssa=True)


# ---------------------------------------------------------------------------
# Positive: DistributedTensor formals + device= → generated domain
# + Buffer.tensor + add_scalar(ctx) + worker= + world_size lowering
# ---------------------------------------------------------------------------


def test_dist_tensor_formal_emits_continuous_tensor_make():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            inp: pl.Tensor[[SIZE], pl.FP32],
            data: pld.DistributedTensor[[SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
        ) -> pl.Tensor[[SIZE], pl.FP32]:
            return out

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            inputs: pl.Tensor[[2, SIZE], pl.FP32],
            outputs: pl.Out[pl.Tensor[[2, SIZE], pl.FP32]],
        ) -> pl.Tensor[[2, SIZE], pl.FP32]:
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                # Manually hoist the per-rank slices so the tensor.slice
                # host_orch handler lands in AssignStmt position (in production
                # this hoisting is done by FlattenCallExpr).
                inp_r = inputs[r]
                out_r = outputs[r]
                self.chip_orch(inp_r, data, out_r, device=r)
            return outputs

    code = _lower(Prog)

    # for r in range(..., world_size, ...):  ← world_size lowering in loop bound.
    assert re.search(r"for \w+ in range\(.*\bworld_size\b.*\):", code), code
    # Buffer.tensor for the DistributedTensor formal — keyed on
    # the alloc op's LHS name_hint (``data_buf``).
    assert re.search(
        r'__comm_d0\.member\(__comm_d0_ranks\[\w+\]\)\.buffers\["data_buf"\]\.tensor\('
        r"shapes=\(64,\), dtype=_DTYPE_FLOAT32\)",
        code,
    ), code
    # Trailing per-DistributedTensor ctx scalar — same rank index as
    # the Buffer.tensor above.
    assert re.search(r"\.add_domain_context\(__comm_d0, __comm_d0_ranks\[\w+\]\)", code), code
    assert "pld.system.get_comm_ctx" not in code, code
    # Forward the rank to Simpler as the worker keyword argument.
    assert re.search(r"orch\.submit_next_level\(callables\[\"chip_orch\"\],.*config, worker=\w+\)", code), (
        code
    )
    # Static, fitting views keep the direct wire-tensor form; no host guard call.
    assert "__view_shape = " not in code, code


def test_host_slice_rejects_distributed_window():
    """Window views have no host tensors-dict entry; reject them in the handler."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[16], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            buf = pld.alloc_window_buffer(64)
            data = pld.window(buf, [16], dtype=pl.FP32)
            self.chip(data, device=0)
            _part = pl.slice(data, [8], [0])

    # Materialization is concerned with allocation identity and capacity, not
    # the host codegen's supported operand kinds.
    program = passes.materialize_comm_domain_scopes()(Prog)
    with pytest.raises(ValueError, match="tensor.slice.*supports plain Tensor operands only"):
        codegen.DistributedCodegen().generate(program)


@pytest.mark.parametrize(
    "dim_name", ["rows", "min", "builtins", "ValueError", "enumerate", "__comm_d0_ranks"]
)
def test_symbolic_window_slot_emits_capacity_guard(dim_name):
    """A symbolic slot size is checked at the window declaration, before the loop."""

    # Symbolic dimensions keep their source names through SSA.
    rows = pl.dynamic(dim_name)

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            data: pld.DistributedTensor[[SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
        ) -> pl.Tensor[[SIZE], pl.FP32]:
            return out

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            outputs: pl.Out[pl.Tensor[[rows, SIZE], pl.FP32]],
        ) -> pl.Tensor[[rows, SIZE], pl.FP32]:
            data_buf = pld.alloc_window_buffer(pld.world_size() * SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                out_r = outputs[r]
                self.chip_orch(data, out_r, device=r)
            return outputs

    code = _lower(Prog, convert_to_ssa=True)
    assert code.count("__view_shape = ") == 1
    tree = ast.parse(code)
    host = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name != "_intermediate_specs")
    start = next(
        i
        for i, n in enumerate(host.body)
        if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "__view_shape"
    )
    imports = [stmt for stmt in tree.body if isinstance(stmt, ast.Import)]
    rank_map = next(
        n
        for n in host.body
        if isinstance(n, ast.Assign) and any(isinstance(e, ast.DictComp) for e in ast.walk(n.value))
    )
    lookup = compile(ast.Module([*imports, rank_map], []), "<rank-map>", "exec")
    owned = SimpleNamespace(workers=(2, 0))
    borrowed = SimpleNamespace(workers=(), contexts={2: SimpleNamespace(domain_rank=3)})
    for domain, expected in [(owned, {2: 0, 0: 1}), (borrowed, {2: 3})]:
        namespace = {dim_name: 2, "__comm_d0": domain}
        exec(lookup, namespace)
        assert namespace[dim_name] == 2
        assert namespace[ast.unparse(rank_map.targets[0])] == expected
    guard = imports + host.body[start : start + 4]
    loop = next(n for n in ast.walk(tree) if isinstance(n, ast.For))
    assert guard[-1].lineno < loop.lineno
    check = compile(ast.Module(guard, []), "<window-check>", "exec")
    exec(check, {"world_size": 1, dim_name: 2})
    with pytest.raises(ValueError, match="exceeds its backing window slot"):
        exec(check, {"world_size": 0, dim_name: 2})
    assert re.search(r"__slot_bytes = .*world_size", code), code
    compile(code, "<host_orch>", "exec")


def test_symbolic_window_guard_is_emitted_once_for_multiple_dispatches():
    """A declaration checks capacity once even when multiple dispatches consume it."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            data: pld.DistributedTensor[[SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
        ) -> pl.Tensor[[SIZE], pl.FP32]:
            return out

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            outputs: pl.Out[pl.Tensor[[4, SIZE], pl.FP32]],
        ) -> pl.Tensor[[4, SIZE], pl.FP32]:
            data_buf = pld.alloc_window_buffer(pld.world_size() * SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            out0 = outputs[0]
            out1 = outputs[1]
            self.chip_orch(data, out0, device=0)
            self.chip_orch(data, out1, device=1)
            return outputs

    code = _lower(Prog)
    assert code.count("__view_shape = ") == 1, code
    assert code.count('.buffers["data_buf"].tensor(') == 2, code
    compile(code, "<host_orch>", "exec")


def test_two_dist_tensor_formals_emit_two_explicit_ctx_scalars():
    """Two explicit ``CommCtx`` args bind two device contexts after tensors."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            data: pld.DistributedTensor[[SIZE], pl.FP32],
            signal: pld.DistributedTensor[[1], pl.INT32],
        ):
            pass  # type: ignore[return-value]

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, destination: pl.Out[pl.Tensor[[1], pl.INT32]]) -> pl.Tensor[[1], pl.INT32]:
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, signal, device=r)
            return pl.assemble(destination, signal, [0])  # type: ignore[return-value]

    code = _lower(Prog)

    # Two Buffer.tensor lines — one per DistributedTensor formal.
    cont_makes = re.findall(
        r'__comm_d0\.member\(__comm_d0_ranks\[\w+\]\)\.buffers\["([^"]+)"\]\.tensor\('
        r"shapes=(\([^)]*\)), dtype=_DTYPE_([A-Z0-9]+)\)",
        code,
    )
    assert len(cont_makes) == 2, code
    # IR-arg order: data first (FP32, name ``data_buf``), then signal (INT32, name ``signal_buf``).
    assert cont_makes[0] == ("data_buf", "(64,)", "FLOAT32"), cont_makes
    assert cont_makes[1] == ("signal_buf", "(1,)", "INT32"), cont_makes
    # Two add_domain_context lines — same rank index, same order as the two formals.
    scalars = re.findall(r"\.add_domain_context\(__comm_d0, __comm_d0_ranks\[(\w+)\]\)", code)
    assert len(scalars) == 2, code
    assert scalars[0] == scalars[1], scalars  # both subscript the same rank


def test_wrapper_forwards_explicit_comm_ctx_param_as_scalar_name():
    """A materialized wrapper ctx param is already a scalar value, not a get_comm_ctx local."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_inner(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            pass  # type: ignore[return-value]

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_wrapper(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            self.chip_inner(data)  # type: ignore[return-value]

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, destination: pl.Out[pl.Tensor[[SIZE], pl.FP32]]) -> pl.Tensor[[SIZE], pl.FP32]:
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip_wrapper(data, device=r)
            return pl.assemble(destination, data, [0])  # type: ignore[return-value]

    code = _lower(Prog)

    assert re.search(r"\.add_domain_context\(__comm_d0, __comm_d0_ranks\[\w+\]\)", code), code
    assert "pld.system.get_comm_ctx" not in code, code


def test_const_device_kwarg_renders_literal_worker():
    """``device=0`` selects worker zero and looks up its rank in the domain.

    The dispatch call is in an ``AssignStmt`` (rather than the outer ``return``)
    because DistributedCodegen routes chip-orch dispatches through
    ``TryEmitHierarchyCall`` only from the AssignStmt visitor — see
    [distributed_codegen.cpp:248-280](../../../src/codegen/distributed/distributed_codegen.cpp#L248).
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            data: pld.DistributedTensor[[SIZE], pl.FP32],
            out: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
        ) -> pl.Tensor[[SIZE], pl.FP32]:
            return out

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, out: pl.Out[pl.Tensor[[SIZE], pl.FP32]]) -> pl.Tensor[[SIZE], pl.FP32]:
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            result: pl.Tensor[[SIZE], pl.FP32] = self.chip_orch(data, out, device=0)
            return result

    code = _lower(Prog)
    assert re.search(r"orch\.submit_next_level\(callables\[\"chip_orch\"\],.*config, worker=0\)", code), code
    assert "__comm_d0.member(__comm_d0_ranks[0]).buffers" in code, code
    assert ".add_domain_context(__comm_d0, __comm_d0_ranks[0])" in code, code


def test_comm_group_program_emits_retained_domain():
    """Direct execution reacquires the domain without exiting the handle's own scope."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            pass  # type: ignore[return-value]

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, destination: pl.Out[pl.Tensor[[SIZE], pl.FP32]]) -> pl.Tensor[[SIZE], pl.FP32]:
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            return pl.assemble(destination, data, [0])  # type: ignore[return-value]

    code = _lower(Prog)
    assert "host_orch._has_internal_domains = True" in code
    assert "__comm_d0 = orch.get_or_allocate_domain(" in code
    assert "retain_after_run=persistent," in code
    assert 'name=domain_prefix + "comm_d0",' in code
    # Empty CommDomainScopeStmt.devices_ (this program declares no explicit subset on
    # the alloc) lowers to `members=[*range(world_size)]` — resolved at
    # orch_fn time against the runner-bound `world_size` kwarg.
    assert "members=[*range(world_size)]," in code
    # window_size is the sum of aligned physical slot sizes. Each spec keeps
    # its exact logical size in count and exposes only its physical size via
    # nbytes.
    # Single slot → `window_size=((((64 * 4) + 63) // 64) * 64),`. The inner
    # parentheses come from the Mul expression.
    aligned_size = r"\(\(\(\(64 \* 4\) \+ 63\) // 64\) \* 64\)"
    assert re.search(rf"window_size=\({aligned_size}\),", code), code
    assert re.search(
        rf'CommBufferSpec\(name="data_buf", dtype="opaque", count=\(64 \* 4\), nbytes={aligned_size}\),',
        code,
    ), code
    # All buffer and context lookups go through the handle; the legacy
    # ``contexts`` parameter must not appear anywhere.
    assert "contexts[" not in code, code
    assert re.search(r"__comm_d0\.member\(__comm_d0_ranks\[\w+\]\)\.buffers", code), code


def test_host_binds_partial_chip_return_after_direction_promotion():
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def update(self, b: pl.InOut[pl.Tensor[[8], pl.FP32]]):
            return

        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(
            self, a: pl.Out[pl.Tensor[[8], pl.FP32]], b: pl.Out[pl.Tensor[[8], pl.FP32]]
        ) -> pl.Tensor[[8], pl.FP32]:
            self.update(b)
            return a

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self, a: pl.Out[pl.Tensor[[8], pl.FP32]], b: pl.Out[pl.Tensor[[8], pl.FP32]]
        ) -> pl.Tensor[[8], pl.FP32]:
            result = self.chip(a, b, device=0)
            return result

    after = passes.convert_tensor_to_tile_ops()(Before)
    chip = after["chip"]
    assert chip is not None
    assert [p.name_hint for p in chip.params] == ["b", "a"]
    assert ir.returned_param_indices(chip, after) == [1]
    code = _lower(after)
    assert 'tensors["result"] = tensors["a"]' in code, code


def test_comm_buffer_specs_align_each_physical_allocation():
    """An odd FP16 data buffer must not misalign the following INT32 signal."""

    @pl.program
    class Prog:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip_orch(
            self,
            data: pld.DistributedTensor[[17], pl.FP16],
            signal: pld.DistributedTensor[[2], pl.INT32],
        ) -> pl.Tensor[[17], pl.FP16]:
            return data  # type: ignore[return-value]

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, destination: pl.Out[pl.Tensor[[17], pl.FP16]]) -> pl.Tensor[[17], pl.FP16]:
            data_buf = pld.alloc_window_buffer(17 * pl.FP16.get_byte())
            signal_buf = pld.alloc_window_buffer(2 * pl.INT32.get_byte())
            data = pld.window(data_buf, [17], dtype=pl.FP16)
            signal = pld.window(signal_buf, [2], dtype=pl.INT32)
            return pl.assemble(destination, self.chip_orch(data, signal, device=0), [0])

    code = _lower(Prog)
    data_logical = r"\(17 \* 2\)"
    signal_logical = r"\(2 \* 4\)"
    data_alloc = rf"\(\(\({data_logical} \+ 63\) // 64\) \* 64\)"
    signal_alloc = rf"\(\(\({signal_logical} \+ 63\) // 64\) \* 64\)"
    assert re.search(
        rf'CommBufferSpec\(name="data_buf", dtype="opaque", count={data_logical}, nbytes={data_alloc}\),',
        code,
    ), code
    assert re.search(
        (
            rf'CommBufferSpec\(name="signal_buf", dtype="opaque", '
            rf"count={signal_logical}, nbytes={signal_alloc}\),"
        ),
        code,
    ), code
    assert re.search(rf"window_size=\({data_alloc}\) \+ \({signal_alloc}\),", code), code


def test_comm_buffer_specs_isolate_signal_and_counts_cache_lines():
    """Scalar count writeback must not overwrite a peer's signal credits.

    The L2 all_to_all_v P=2, B=4 layout places a 32-byte signal before
    8-byte counts and recv slots. Rounding each to 32 bytes shares a 64-byte
    cache line between signal and counts, so a counts DCCI can lose credits.
    """

    @pl.program
    class Prog:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip_orch(
            self,
            stage: pld.DistributedTensor[[8, SIZE], pl.FP32],
            data: pld.DistributedTensor[[8, SIZE], pl.FP32],
            signal: pld.DistributedTensor[[2, 4], pl.INT32],
            counts: pld.DistributedTensor[[2, 1], pl.INT32],
            recv: pld.DistributedTensor[[2, 1], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            stage_buf = pld.alloc_window_buffer(2048)
            data_buf = pld.alloc_window_buffer(2048)
            signal_buf = pld.alloc_window_buffer(32)
            counts_buf = pld.alloc_window_buffer(8)
            recv_buf = pld.alloc_window_buffer(8)
            stage = pld.window(stage_buf, [8, SIZE], dtype=pl.FP32)
            data = pld.window(data_buf, [8, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [2, 4], dtype=pl.INT32)
            counts = pld.window(counts_buf, [2, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [2, 1], dtype=pl.INT32)
            self.chip_orch(stage, data, signal, counts, recv, device=0)
            return 0

    code = _lower(Prog)
    for name, logical_bytes in (("signal_buf", 32), ("counts_buf", 8), ("recv_buf", 8)):
        # Each small slot gets one complete cache line; count still exposes
        # the original logical bytes rather than the padded allocation.
        alloc_bytes = f"((({logical_bytes} + 63) // 64) * 64)"
        assert (
            f'CommBufferSpec(name="{name}", dtype="opaque", count={logical_bytes}, nbytes={alloc_bytes}),'
        ) in code, code


@pytest.mark.parametrize("nr,stride", [(2, 1), (2, 4), (2, 17), (4, 4), (4, 17)])
def test_comm_signal_and_counts_do_not_share_cache_lines(nr, stride):
    """Counts staging must not flush stale signal credits from a shared line.

    In the failing P=2/B=4 layout, the 32-byte signal was followed immediately
    by send_counts. A slow rank staging counts could erase a faster peer's
    Barrier A credits. Check the emitted sizes, including odd lane widths,
    rather than merely checking that each start is DMA-aligned.
    """

    @pl.program
    class Prog:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip_orch(
            self,
            signal: pld.DistributedTensor[[nr, stride], pl.INT32],
            counts: pld.DistributedTensor[[nr, 1], pl.INT32],
            recv: pld.DistributedTensor[[nr, 1], pl.INT32],
        ):
            return recv

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            signal_buf = pld.alloc_window_buffer(nr * stride * pl.INT32.get_byte())
            counts_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
            recv_buf = pld.alloc_window_buffer(nr * pl.INT32.get_byte())
            signal = pld.window(signal_buf, [nr, stride], dtype=pl.INT32)
            counts = pld.window(counts_buf, [nr, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [nr, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(signal, counts, recv, device=r)
            return recv

    # Only constant arithmetic occurs in these generated allocation expressions.
    # Interpret that AST directly so the test uses the allocator's emitted sizes.
    operations: dict[type[ast.operator], Callable[[int, int], int]] = {
        ast.Add: operator.add,
        ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv,
    }

    def constant_size(node: ast.expr) -> int:
        if isinstance(node, ast.Constant):
            assert isinstance(node.value, int)
            return node.value
        assert isinstance(node, ast.BinOp), ast.dump(node)
        return operations[type(node.op)](constant_size(node.left), constant_size(node.right))

    specs = []
    for node in ast.walk(ast.parse(_lower(Prog))):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "CommBufferSpec"
        ):
            fields = {kw.arg: kw.value for kw in node.keywords}
            specs.append((constant_size(fields["count"]), constant_size(fields["nbytes"])))
    assert [logical for logical, _ in specs] == [nr * stride * 4, nr * 4, nr * 4]
    previous_lines = set()
    offset = 0
    for logical, physical in specs:
        assert physical >= logical
        assert offset % 32 == 0  # Preserve the existing MTE/CCU contract too.
        lines = set(range(offset // 64, (offset + logical - 1) // 64 + 1))
        assert previous_lines.isdisjoint(lines), "DCCI can overwrite another communication buffer"
        previous_lines.update(lines)
        offset += physical
    assert offset % 64 == 0  # The last buffer's writeback must stay in the domain.


# ---------------------------------------------------------------------------
# Negative / regression
# ---------------------------------------------------------------------------


def test_comm_less_dispatch_forwards_worker():
    """A CHIP call without communication windows still selects its worker explicitly."""

    @pl.program
    class Prog:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.SubWorker)
        def chip_worker(
            self, x: pl.Tensor[[SIZE], pl.FP32], out: pl.Out[pl.Tensor[[SIZE], pl.FP32]]
        ) -> pl.Tensor[[SIZE], pl.FP32]:
            y: pl.Tensor[[SIZE], pl.FP32] = pl.add(x, x)
            return pl.tensor.assemble(out, y, [0])

        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip_orch(
            self, x: pl.Tensor[[SIZE], pl.FP32], out: pl.Out[pl.Tensor[[SIZE], pl.FP32]]
        ) -> pl.Tensor[[SIZE], pl.FP32]:
            y: pl.Tensor[[SIZE], pl.FP32] = self.chip_worker(x, out)
            return y

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self, x: pl.Tensor[[SIZE], pl.FP32], out: pl.Out[pl.Tensor[[SIZE], pl.FP32]]
        ) -> pl.Tensor[[SIZE], pl.FP32]:
            y: pl.Tensor[[SIZE], pl.FP32] = self.chip_orch(x, out, worker=1)
            return y

    code = _lower(Prog)
    assert 'orch.submit_next_level(callables["chip_orch"], _ta_0, config, worker=1)' in code
    assert "__next_worker" not in code
    assert ".buffers[" not in code, code
    assert "__comm_d0[" not in code, code
    assert "allocate_domain" not in code, code
    # The per-call snapshot scope must not introduce a communication domain.
    assert [line.strip() for line in code.splitlines() if "with orch" in line] == ["with orch.scope():"]
    assert 'with orch.scope():\n        orch.submit_next_level(callables["chip_orch"]' in code


def test_world_size_lowers_to_kwarg_in_expression_context():
    """``pld.system.world_size()`` is recognised by the expression visitor
    regardless of where it appears (loop bound, allocation arg, etc.).

    Both the alloc-size form (``alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())`` —
    flows through ``EmitCommDomainAllocations``' per-slot ``VisitExpr``) and
    the loop-bound form (``pl.range(pld.world_size())``) must lower to a bare
    reference to the ``world_size`` kwarg in the emitted python.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, signal: pld.DistributedTensor[[1], pl.INT32]):
            pass  # type: ignore[return-value]

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, destination: pl.Out[pl.Tensor[[1], pl.INT32]]) -> pl.Tensor[[1], pl.INT32]:
            # alloc size threading pld.world_size() — exercises the alloc-arg path.
            buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            signal = pld.window(buf, [1], dtype=pl.INT32)
            # loop bound — exercises the for-stop path.
            for r in pl.range(pld.world_size()):
                self.chip_orch(signal, device=r)
            return pl.assemble(destination, signal, [0])  # type: ignore[return-value]

    code = _lower(Prog)
    # The literal ``pld.system.world_size()`` call must NOT survive into the
    # emitted python.
    assert "pld.system.world_size" not in code, code
    # Loop bound: bare `world_size` reference.
    assert re.search(r"for \w+ in range\(.*\bworld_size\b.*\):", code), code
    # Alloc-size: the CommBufferSpec / window_size args carry a dynamic
    # `world_size * 4` expression in place of a constant nbytes literal.
    assert re.search(r"window_size=\(.*\bworld_size\b.*\),", code), code
    assert re.search(r"CommBufferSpec\(.*\bworld_size\b.*\),", code), code
    # Runtime-sized slots need the same cache-line isolation as static ones.
    assert re.search(r"nbytes=\(\(\(.*\bworld_size\b.* \+ 63\) // 64\) \* 64\)", code), code
    # The legacy ``len(contexts)`` form must not survive.
    assert "len(contexts)" not in code, code


def test_hoisted_world_size_temp_in_alloc_size_lowers_to_kwarg():
    """Post-SSA ``n = pld.world_size(); alloc(n * 4)`` must not reference ``n``
    inside ``allocate_domain`` before the body assigns it.

    ``EmitCommDomainAllocations`` runs before the function-body walk, so slot
    sizes must unwrap CSE/SSA temps back to ``world_size`` (mirrors
    ``CollectCommGroups``' ``UnwrapStopExpr`` for loop bounds).
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, signal: pld.DistributedTensor[[1], pl.INT32]):
            pass  # type: ignore[return-value]

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, destination: pl.Out[pl.Tensor[[1], pl.INT32]]) -> pl.Tensor[[1], pl.INT32]:
            n = pld.world_size()
            buf = pld.alloc_window_buffer(n * pl.INT32.get_byte())
            signal = pld.window(buf, [1], dtype=pl.INT32)
            for r in pl.range(n):
                self.chip_orch(signal, device=r)
            return pl.assemble(destination, signal, [0])  # type: ignore[return-value]

    code = _lower(Prog)
    assert re.search(r"window_size=\(.*\bworld_size\b.*\),", code), code
    assert re.search(r"CommBufferSpec\(.*\bworld_size\b.*\),", code), code
    alloc_block = code.split("__comm_d0 = orch.get_or_allocate_domain(")[1].split("retain_after_run=")[0]
    assert "n__ssa_v0" not in alloc_block and " n " not in alloc_block and " n*" not in alloc_block, code


# ---------------------------------------------------------------------------
# Multi-comm-domain: two allocs dispatched to disjoint device subsets emit
# nested domain scopes and route each
# DistributedTensor through its own ``__comm_d<idx>`` handle.
# Mirrors the IR-level test
# ``test_two_allocs_different_descriptors_two_groups`` in
# tests/ut/ir/transforms/test_materialize_comm_domain_scopes.py.
# ---------------------------------------------------------------------------


def test_two_groups_emit_domain_acquisitions():
    """Two ``pld.alloc_window_buffer`` allocs dispatched to disjoint
    device subsets (``device=0/1`` vs ``device=2/3``) acquire two
    domains. Each dispatch routes its
    DistributedTensor arg through the matching ``__comm_d<idx>`` handle.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch_a(self, a: pld.DistributedTensor[[SIZE], pl.FP32]):
            return a

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch_b(self, b: pld.DistributedTensor[[SIZE], pl.FP32]):
            return b

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf_a = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            buf_b = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            a = pld.window(buf_a, [SIZE], dtype=pl.FP32)
            b = pld.window(buf_b, [SIZE], dtype=pl.FP32)
            self.chip_orch_a(a, device=0)
            self.chip_orch_a(a, device=1)
            self.chip_orch_b(b, device=2)
            self.chip_orch_b(b, device=3)
            return 0

    code = _lower(Prog)

    # Both groups emit their own allocate_domain block, in source order.
    d0_match = re.search(
        r'__comm_d0 = orch\.get_or_allocate_domain\(\s*name=domain_prefix \+ "comm_d0",\s*members=\[0, 1\],',
        code,
    )
    d1_match = re.search(
        r'__comm_d1 = orch\.get_or_allocate_domain\(\s*name=domain_prefix \+ "comm_d1",\s*members=\[2, 3\],',
        code,
    )
    assert d0_match is not None, code
    assert d1_match is not None, code
    assert d0_match.start() < d1_match.start(), code

    # Each dispatch's DistributedTensor arg routes through the right handle.
    # group A dispatches: __comm_d0.member(rank).buffers["buf_a"].tensor(...)
    # and add_domain_context(__comm_d0, rank).
    assert re.search(
        r'__comm_d0\.member\(__comm_d0_ranks\[\w+\]\)\.buffers\["buf_a"\]\.tensor\(',
        code,
    ), code
    assert re.search(
        r'__comm_d1\.member\(__comm_d1_ranks\[\w+\]\)\.buffers\["buf_b"\]\.tensor\(',
        code,
    ), code
    # The trailing per-tensor ctx scalar uses the matching handle too.
    assert re.search(r"\.add_domain_context\(__comm_d0, __comm_d0_ranks\[\w+\]\)", code), code
    assert re.search(r"\.add_domain_context\(__comm_d1, __comm_d1_ranks\[\w+\]\)", code), code


def test_two_groups_handle_routing_is_per_dispatch_not_state_bleed():
    """Two dispatches, one per group, using the *same* ``chip_orch`` callee
    must each route through the handle of their own group — even though
    nothing about the callee signature changes between calls. Rules out a
    bug where ``EmitCallToWorker`` caches the first dispatch's handle and
    reuses it for the second (state-bleed); the routing comes from the
    arg's ``WindowBuffer`` identity, not from any per-callee state.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, x: pld.DistributedTensor[[SIZE], pl.FP32]):
            return x

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf_a = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            buf_b = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            a = pld.window(buf_a, [SIZE], dtype=pl.FP32)
            b = pld.window(buf_b, [SIZE], dtype=pl.FP32)
            # buf_a → group on {0}; buf_b → group on {2}. Distinct device
            # subsets → distinct CommGroups even though the *same*
            # chip_orch is dispatched against each. The handle picked at
            # emit time must reflect the *arg's* WindowBuffer, not any
            # callee-keyed cache.
            self.chip_orch(a, device=0)
            self.chip_orch(b, device=2)
            return 0

    code = _lower(Prog)

    # Each dispatch site emits one Buffer.tensor line; the handle
    # prefix uniquely identifies the group.
    cont_makes = re.findall(
        r'(__comm_d\d+)\.member\(\1_ranks\[\w+\]\)\.buffers\["([^"]+)"\]\.tensor\(',
        code,
    )
    assert cont_makes == [
        ("__comm_d0", "buf_a"),
        ("__comm_d1", "buf_b"),
    ], (cont_makes, code)

    # Each dispatch's explicit ctx scalar follows the same routing.
    scalars = re.findall(r"\.add_domain_context\((__comm_d\d+), \1_ranks\[\w+\]\)", code)
    assert scalars == ["__comm_d0", "__comm_d1"], (scalars, code)


def test_shared_domain_does_not_serialize_independent_windows():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def read(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf_a = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            buf_b = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            a = pld.window(buf_a, [SIZE], dtype=pl.FP32)
            b = pld.window(buf_b, [SIZE], dtype=pl.FP32)
            self.read(a, worker=0)
            self.read(b, worker=0)
            return 0

    code = _lower(Prog)
    assert code.count("orch.get_or_allocate_domain(") == 1
    assert code.count("orch.submit_next_level(") == 2
    assert code.count(".add_tensor(") == 2
    assert code.count("dtype=_DTYPE_FLOAT32))") == 2
    assert "TensorArgType" not in code
    assert ".add_dep_wait(" not in code


def test_host_submit_deps_lower_to_l3_add_dep_wait():
    """Only a user-declared Submit dependency emits an L3 ordering edge."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self, data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]]
        ) -> pld.DistributedTensor[[SIZE], pl.FP32]:
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            _produced, producer_task = pl.submit(self.chip_orch, data, device=0)
            _consumed, _consumer_task = pl.submit(
                self.chip_orch,
                data,
                device=0,
                deps=[producer_task],
            )
            return 0

    generated = _lower(Prog)

    assert "_ta_0_handle = orch.submit_next_level(" in generated, generated
    assert "producer_task = _ta_0_handle" in generated, generated
    assert "_ta_1.add_dep_wait(producer_task)" in generated, generated
    assert generated.count(".add_dep_wait(") == 1
    assert generated.count(".add_tensor(") == 2
    assert "_ta_1_handle = orch.submit_next_level(" in generated, generated
    assert "_consumer_task = _ta_1_handle" in generated, generated
    assert "_last_task" not in generated, generated
    # The unpacked DistributedTensor results alias comm windows, which resolve
    # through the window handle and never live in the tensors dict.
    assert 'tensors["_produced"]' not in generated, generated
    assert 'tensors["_consumed"]' not in generated, generated
    compile(generated, "<host_orch>", "exec")


def test_host_submit_rejects_local_resource_edges():
    """L3 TaskHandles do not describe a shared local execution calendar."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self, data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]]
        ) -> pld.DistributedTensor[[SIZE], pl.FP32]:
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            _out, tid = pl.submit(self.chip_orch, data, worker=0)
            _out2, _tid2 = pl.submit(self.chip_orch, data, worker=1, resource_deps=[tid])
            return 0

    with pytest.raises(ValueError, match="resource_deps"):
        _lower(Prog)


def test_dist_tensor_result_never_aliases_through_tensors_dict():
    """A window-typed dispatch result must not emit a tensors[...] alias."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self, data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]]
        ) -> pld.DistributedTensor[[SIZE], pl.FP32]:
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            _result = self.chip_orch(data, device=0)
            return 0

    generated = _lower(Prog)

    assert "orch.submit_next_level(" in generated, generated
    assert 'tensors["_result"]' not in generated, generated
    compile(generated, "<host_orch>", "exec")


def test_host_submit_requires_explicit_output_arguments():
    """L3 TaskHandle submits cannot request lower-level output allocation."""

    with pytest.raises(ParserTypeError, match="requires every callee argument, including Out/InOut tensors"):

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.Orchestration)
            def chip_orch(
                self,
                data: pl.Tensor[[SIZE], pl.FP32],
                out: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
            ) -> pl.Tensor[[SIZE], pl.FP32]:
                return out

            @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
            def host_orch(self, data: pl.Tensor[[SIZE], pl.FP32]):
                _out, _task = pl.submit(self.chip_orch, data, device=0)
                return 0


def test_host_submit_rejects_nested_tuple_return():
    """A ``-> pl.Tuple[...]`` callee has no modellable per-element aliasing.

    ``-> pl.Tuple[A, B]`` declares ONE return type, so the Submit's return tuple
    is ``[TupleType(A, B), TaskId]`` — element 0 is the whole inner tuple, which
    the Out-param-ordinal aliasing cannot express. Reject it with an actionable
    message instead of aliasing element 0 to just the first Out param.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            data: pl.Tensor[[SIZE], pl.FP32],
            out_a: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
            out_b: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
        ) -> pl.Tuple[pl.Tensor[[SIZE], pl.FP32], pl.Tensor[[SIZE], pl.FP32]]:
            return self.chip_worker(data, out_a, out_b)

        @pl.function(type=pl.FunctionType.InCore)
        def chip_worker(
            self,
            data: pl.Tensor[[SIZE], pl.FP32],
            out_a: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
            out_b: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
        ) -> tuple[pl.Tensor[[SIZE], pl.FP32], pl.Tensor[[SIZE], pl.FP32]]:
            tile = pl.load(data, [0], [SIZE])
            return pl.store(tile, [0], out_a), pl.store(tile, [0], out_b)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            data: pl.Tensor[[SIZE], pl.FP32],
            out_a: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
            out_b: pl.Out[pl.Tensor[[SIZE], pl.FP32]],
        ):
            _packed, _task = pl.submit(self.chip_orch, data, out_a, out_b, device=0)
            return 0

    with pytest.raises(ValueError, match=r"nested\s+`-> pl\.Tuple\[\.\.\.\]` return"):
        _lower(Prog)


def test_host_allreduce_builtin_codegen_submits_with_callable_key():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            self.chip_orch(data, device=0)
            return 0

    generated, cg = _lower_host_collectives(Prog)

    assert (
        'orch.submit_next_level_group(callables["builtin.tensor.allreduce__sum__fp32"], _ta_1, config,'
        in generated
    )
    assert 'orch.submit_next_level(callables["chip_orch"], _ta_0, config,' in generated
    assert "outer_calendar_hash" not in generated
    assert "_keep.append(_ta_1)" in generated, generated
    assert "CallConfig()" not in generated, generated
    assert "pypto.runtime" not in generated, generated
    assert ".add_scalar(builtins.len(__comm_d0.members))" in generated, generated
    assert ".add_scalar((64))" not in generated, generated
    assert "distributed_collectives" not in generated, generated
    assert "pld_collectives" not in generated, generated
    assert "data = data" not in generated, generated
    assert "add_dep_wait" not in generated, generated

    specs = cg.get_builtin_next_level_specs()
    assert len(specs) == 1
    spec = specs[0]
    assert spec.op_name == "builtin.tensor.allreduce"
    assert spec.variant == "builtin.tensor.allreduce__sum__fp32"
    assert spec.entry_symbol == "builtin_tensor_allreduce__sum__fp32"
    assert spec.template_dir == ":pypto.runtime.builtins.collectives.allreduce"
    assert spec.template_vars == {
        "op_cpp": "ReduceOp::kSum",
        "reduce_inst": "TADD",
        "tile_elements": "256",
        "dtype_cpp": "float",
        "launch_core_count_method": "set_block_num",
    }


@pytest.mark.parametrize(
    ("reduce_op", "op_suffix", "op_cpp", "reduce_inst"),
    [
        (pld.ReduceOp.Sum, "sum", "ReduceOp::kSum", "TADD"),
        (pld.ReduceOp.Max, "max", "ReduceOp::kMax", "TMAX"),
        (pld.ReduceOp.Min, "min", "ReduceOp::kMin", "TMIN"),
        (pld.ReduceOp.Prod, "prod", "ReduceOp::kProd", "TMUL"),
    ],
)
def test_host_allreduce_builtin_supports_every_op(
    reduce_op,
    op_suffix,
    op_cpp,
    reduce_inst,
):
    DTYPE = pl.FP32
    REDUCE_OP = reduce_op
    DTYPE_BYTES = 4

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], DTYPE]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * DTYPE_BYTES)
            signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=DTYPE)
            signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=REDUCE_OP)
            return 0

    generated, cg = _lower_host_collectives(Prog)
    variant = f"builtin.tensor.allreduce__{op_suffix}__fp32"

    assert f'callables["{variant}"]' in generated
    specs = cg.get_builtin_next_level_specs()
    assert len(specs) == 1
    spec = specs[0]
    assert spec.variant == variant
    assert spec.template_vars == {
        "op_cpp": op_cpp,
        "reduce_inst": reduce_inst,
        "tile_elements": "256",
        "dtype_cpp": "float",
        "launch_core_count_method": "set_block_num",
    }


@pytest.mark.parametrize(("first", "second"), [(1024, 16384), (16384, 1024)])
def test_host_mesh_tile_variants_share_by_width_in_either_order(first, second):
    # The same allocation may have differently sized views. Deduplicating on
    # only op and dtype would let the first call choose every later tile.
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[first], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(65536 * pl.FP32.get_byte())
            sig = pld.alloc_window_buffer(pld.world_size() * 4 * pl.INT32.get_byte())
            signal = pld.window(sig, [pld.world_size(), 4], dtype=pl.INT32)
            x = pld.window(buf, [first], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip(x, worker=r)
            pld.tensor.allreduce(x, signal, op=pld.ReduceOp.Sum, core_num=4)
            y = pld.window(buf, [second], dtype=pl.FP32)
            pld.tensor.allreduce(y, signal, op=pld.ReduceOp.Sum, core_num=4)
            z = pld.window(buf, [4, 8192], dtype=pl.FP32)
            pld.tensor.allreduce(z, signal, op=pld.ReduceOp.Sum, core_num=4)
            return 0

    generated, cg = _lower_host_collectives(Prog)
    specs = cg.get_builtin_next_level_specs()
    base = "builtin.tensor.allreduce__sum__fp32"
    wide = base + "__tile4096"
    assert len(specs) == 2
    assert {s.variant: s.template_vars["tile_elements"] for s in specs} == {base: "256", wide: "4096"}
    expected = [base, wide] if first == 1024 else [wide, base]
    assert re.findall(r'callables\["(builtin\.tensor\.allreduce[^"]+)"\]', generated) == [*expected, wide]
    files = pto_backend._materialize_builtin_next_levels(specs)
    for spec in specs:
        path = f"next_levels/{spec.variant}/kernels/aiv/{spec.entry_symbol}_kernel.cpp"
        assert f"kTileCount = {spec.template_vars['tile_elements']};" in files[path]
        assert "{{" not in files[path]
        read_done = files[path].split("TLOAD(recv_tile, remote_g);", 1)[1].split("pto::comm::TNOTIFY(", 1)[0]
        assert "\n    pipe_barrier(PIPE_ALL);" in read_done


@pytest.mark.parametrize(
    ("ascend_backend", "width", "cores", "expected"),
    [
        (BackendType.Ascend910, 16383, 4, "256"),
        (BackendType.Ascend910, 16384, 4, "4096"),
        (BackendType.Ascend910, 16385, 4, "4096"),
        (BackendType.Ascend910, 16384, 8, "256"),
        (BackendType.Ascend910, 32768, 8, "4096"),
        (BackendType.Ascend950, 65536, 4, "256"),
    ],
    indirect=["ascend_backend"],
)
def test_host_tile_selection_uses_payload_and_parallelism(ascend_backend, width, cores, expected):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[width], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(width * pl.FP32.get_byte())
            sig = pld.alloc_window_buffer(pld.world_size() * 8 * pl.INT32.get_byte())
            signal = pld.window(sig, [pld.world_size(), 8], dtype=pl.INT32)
            data = pld.window(buf, [width], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip(data, worker=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=cores)
            pld.tensor.broadcast(data, signal, root=1, core_num=cores)
            return 0

    generated, cg = _lower_host_collectives(Prog)
    specs = cg.get_builtin_next_level_specs()
    assert len(specs) == 2
    assert all(s.template_vars["tile_elements"] == expected for s in specs)
    assert f".add_scalar({cores})" in generated


@pytest.mark.parametrize(("width", "striped"), [(4096, "256"), (16384, "4096")])
def test_host_row_tiles_exclude_rank_dimension(width, striped):
    # A runtime rank count leaves the per-peer payload known.
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[NR, width], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(pld.world_size() * width * pl.FP32.get_byte())
            sig = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            signal = pld.window(sig, [pld.world_size()], dtype=pl.INT32)
            data = pld.window(buf, [pld.world_size(), width], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip(data, worker=r)
            pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
            return 0

    _, cg = _lower_host_collectives(Prog)
    assert {s.op_name: s.template_vars["tile_elements"] for s in cg.get_builtin_next_level_specs()} == {
        "builtin.tensor.reduce_scatter": striped,
    }


def test_host_mesh_retains_portable_tile_for_unknown_payload_or_untuned_reduction():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, data: pld.DistributedTensor[[65536], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            buf = pld.alloc_window_buffer(pld.world_size() * 65536 * pl.FP32.get_byte())
            sig = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            signal = pld.window(sig, [pld.world_size()], dtype=pl.INT32)
            full = pld.window(buf, [65536], dtype=pl.FP32)
            dynamic = pld.window(buf, [pld.world_size(), 65536], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip(full, worker=r)
            pld.tensor.allreduce(dynamic, signal, op=pld.ReduceOp.Sum)
            pld.tensor.allreduce(full, signal, op=pld.ReduceOp.Max)
            half = pld.window(buf, [65536], dtype=pl.FP16)
            pld.tensor.allreduce(half, signal, op=pld.ReduceOp.Sum)
            return 0

    _, cg = _lower_host_collectives(Prog)
    specs = cg.get_builtin_next_level_specs()
    assert len(specs) == 3
    assert all(s.template_vars["tile_elements"] == "256" for s in specs)


def test_host_allreduce_multicore_codegen_propagates_launch_count():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(pld.world_size() * 4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size(), 4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)
            return 0

    generated, cg = _lower_host_collectives(Prog)

    assert ".add_scalar(4)" in generated, generated
    assert ".block_dim" not in generated, generated
    specs = cg.get_builtin_next_level_specs()
    assert len(specs) == 1
    assert specs[0].template_vars["launch_core_count_method"] == "set_block_num"


def test_host_allreduce_reuses_variant_across_core_counts():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf_2 = pld.alloc_window_buffer(pld.world_size() * 2 * pl.INT32.get_byte())
            signal_buf_4 = pld.alloc_window_buffer(pld.world_size() * 4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal_2 = pld.window(signal_buf_2, [pld.world_size(), 2], dtype=pl.INT32)
            signal_4 = pld.window(signal_buf_4, [pld.world_size(), 4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal_2, op=pld.ReduceOp.Sum, core_num=2)
            pld.tensor.allreduce(data, signal_4, op=pld.ReduceOp.Sum, core_num=4)
            return 0

    generated, cg = _lower_host_collectives(Prog)

    assert generated.count('callables["builtin.tensor.allreduce__sum__fp32"]') == 2, generated
    assert ".add_scalar(2)" in generated, generated
    assert ".add_scalar(4)" in generated, generated
    assert len(cg.get_builtin_next_level_specs()) == 1


def test_host_allreduce_builtin_codegen_supports_fp16_variant():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[17], pl.FP16]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(17 * pl.FP16.get_byte())
            signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            data = pld.window(data_buf, [17], dtype=pl.FP16)
            signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return 0

    generated, cg = _lower_host_collectives(Prog)
    variant = "builtin.tensor.allreduce__sum__fp16"
    assert f'callables["{variant}"]' in generated
    specs = cg.get_builtin_next_level_specs()
    assert len(specs) == 1
    assert specs[0].variant == variant
    assert specs[0].template_vars == {
        "op_cpp": "ReduceOp::kSum",
        "reduce_inst": "TADD",
        "tile_elements": "256",
        "dtype_cpp": "half",
        "launch_core_count_method": "set_block_num",
    }


def test_implicit_host_allreduce_builtin_codegen_materializes_signal():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            data = pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)
            self.chip_orch(data, device=0)
            return 0

    generated, cg = _lower_host_collectives(Prog)

    assert 'callables["builtin.tensor.allreduce__sum__fp32"]' in generated, generated
    assert 'window_members(__comm_d0, _ta_1_workers, "__allreduce_signal_buf_0"' in generated, generated
    assert 'buffers["data_buf"]' in generated, generated
    assert 'buffers["signal_buf"]' not in generated, generated
    assert 'orch.submit_next_level_group(callables["builtin.tensor.allreduce__sum__fp32"]' in generated, (
        generated
    )
    assert ".add_scalar(builtins.len(__comm_d0.members))" in generated, generated
    assert "data = data" not in generated, generated

    specs = cg.get_builtin_next_level_specs()
    assert len(specs) == 1
    assert specs[0].variant == "builtin.tensor.allreduce__sum__fp32"


def test_independent_blocking_collectives_submit_one_group_each():
    """One late producer of a must not let just one worker enter b first."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def produce(self, data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            a_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            b_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            a = pld.window(a_buf, [SIZE], dtype=pl.FP32)
            b = pld.window(b_buf, [SIZE], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                a_rank = pld.window(a_buf, [SIZE], dtype=pl.FP32)
                b_rank = pld.window(b_buf, [SIZE], dtype=pl.FP32)
                self.produce(a_rank, worker=r)
                self.produce(b_rank, worker=r)
            pld.tensor.allreduce(a, op=pld.ReduceOp.Sum)
            pld.tensor.allreduce(b, op=pld.ReduceOp.Sum)
            return 0

    code, _ = _lower_host_collectives(Prog)
    assert code.count('orch.submit_next_level_group(callables["builtin.tensor.allreduce__sum__fp32"]') == 2, (
        code
    )
    assert 'orch.submit_next_level(callables["builtin.' not in code
    assert "add_dep_wait(" not in code


@pytest.mark.parametrize(("all_workers", "borrowed"), [(False, False), (True, False), (False, True)])
def test_builtin_group_expands_workers_and_real_operands(monkeypatch, all_workers, borrowed):
    from unittest.mock import Mock  # noqa: PLC0415

    interface = pytest.importorskip("simpler.task_interface")
    from simpler.buffer import mint_owner_instance_id, wrap_device_malloc  # noqa: PLC0415
    from simpler.callable_identity import CallableHandle  # noqa: PLC0415
    from simpler.orchestrator import Orchestrator  # noqa: PLC0415

    # Both names are valid shape bindings even when the Group needs the helpers.
    rows, cols = pl.dynamic("window_members"), pl.dynamic("GroupTaskArgs")

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def init(self, data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[rows, cols], pl.FP32]):
            buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(buf, [SIZE], dtype=pl.FP32)
            rank_one = pld.window(buf, [SIZE], dtype=pl.FP32)
            rank_three = pld.window(buf, [SIZE], dtype=pl.FP32)
            self.init(rank_one, worker=1)
            self.init(rank_three, worker=3)
            pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)

    @pl.program
    class World:
        @pl.function(type=pl.FunctionType.Orchestration)
        def init(self, data: pl.InOut[pld.DistributedTensor[[SIZE], pl.FP32]]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[rows, cols], pl.FP32]):
            buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data = pld.window(buf, [SIZE], dtype=pl.FP32)
            for r in pl.range(pld.world_size()):
                rank_data = pld.window(buf, [SIZE], dtype=pl.FP32)
                self.init(rank_data, worker=r)
            pld.tensor.allreduce(data, op=pld.ReduceOp.Sum)

    source, _ = _lower_host_collectives(World if all_workers else Prog)
    namespace = {}
    exec(source, namespace)
    owner = mint_owner_instance_id()
    workers = (0, 1, 2, 3) if all_workers else (1, 3)
    # Domain rank order can differ from dispatch order even on the owning L3.
    domain_workers = (0, 3, 2, 1) if borrowed else workers[::-1]
    topology = []
    contexts = {}
    for rank, worker in enumerate(domain_workers):
        if worker not in workers:
            topology.append(interface.CommDomainMember(1, worker, rank, rank))
            continue
        buffers = {
            name: wrap_device_malloc(0x1000 * ident, 256, owner, ident, owner_worker_id=worker)
            for ident, name in enumerate(("buf", "__allreduce_signal_buf_0"), 2 * rank + 1)
        }
        topology.append(interface.CommDomainMember(0, worker, rank, rank, buffers))
        contexts[worker] = interface.ChipDomainContext(
            "d", rank, len(domain_workers), 100 + worker, 0, 512, buffers
        )
    # An owner can have no mappings. A borrower sees only its local grants.
    domain = interface.CommDomainHandle(
        name="d",
        workers=() if borrowed else domain_workers,
        members=tuple(topology),
        contexts=contexts if borrowed else {},
        ref=interface.CommDomainRef(owner, 1, 1),
        _release_fn=None if borrowed else Mock(),
        _domain_ranks={w: ctx.domain_rank for w, ctx in contexts.items()},
    )
    controller = Mock()
    controller.get_or_allocate_domain.return_value = domain
    chip = CallableHandle("sha256:" + "00" * 32, "CHIP_CALLABLE", "LOCAL_CHIP")
    namespace["host"](
        controller,
        None,
        None,
        tensors={"x": Mock(shapes=(7, 3))},
        callables={"init": chip, "builtin.tensor.allreduce__sum__fp32": chip},
        sub_ids={},
        _keep=[],
        world_size=4,
    )
    assert controller.get_or_allocate_domain.call_args.kwargs["members"] == list(workers)
    assert bool(domain.contexts) == borrowed
    assert controller.submit_next_level.call_count == len(workers)
    controller.submit_next_level_group.assert_called_once()
    submit = controller.submit_next_level_group.call_args
    assert isinstance(submit.args[1], interface.GroupTaskArgs)

    # Supply contexts only for local Simpler expansion of the captured template.
    sink = Mock()
    orch = Orchestrator(sink)
    monkeypatch.setattr(domain, "contexts", contexts)
    monkeypatch.setattr(orch, "_lookup_domain", lambda *_: domain)
    orch.submit_next_level_group(*submit.args, **submit.kwargs)
    sink.submit_next_level_group.assert_called_once()
    _, _, _, members, _, targets, *_ = sink.submit_next_level_group.call_args.args
    assert targets == list(workers)
    for worker, member in zip(workers, members, strict=True):
        # The data and its synthesized signal share a domain but need both context slots.
        assert [member.tag(i) for i in range(member.tensor_count())] == [interface.TensorArgType.INOUT] * 2
        assert member.tensor(0) == contexts[worker].buffers["buf"].tensor((SIZE,), interface.DataType.FLOAT32)
        assert [member.scalar(i) for i in range(member.scalar_count())] == [
            len(domain_workers),
            100 + worker,
            100 + worker,
            1,
        ]


def test_host_spmd_and_collective_keep_their_own_worker_order():
    """A user group can visit a subgroup in reverse communication rank order."""

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, signal: pld.DistributedTensor[[2], pl.INT32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            buf = pld.alloc_window_buffer(2 * pl.INT32.get_byte())
            signal = pld.window(buf, [2], dtype=pl.INT32)
            with pld.spmd([3, 1]):
                self.chip(signal)
            pld.tensor.barrier(signal)

    program = passes.outline_cluster_scopes()(Program)
    program = passes.derive_call_directions()(program)
    program = passes.materialize_comm_domain_scopes()(program)
    program = passes.lower_host_tensor_collectives()(program)
    groups = [f for f in program.functions.values() if f.func_type == ir.FunctionType.Spmd]
    assert len(groups) == 2 and all(f.attrs["dispatch_level"] == "HOST" for f in groups)
    ir.assert_structural_equal(program, ir.deserialize(ir.serialize(program)))
    program = passes.materialize_dist_tensor_ctx()(program)
    source = codegen.DistributedCodegen().generate(program)
    assert source.count("orch.submit_next_level_group(") == 2
    assert "_ta_0_workers = [3, 1]" in source
    assert "_ta_1_workers = [1, 3]" in source
    assert 'callables["builtin.tensor.barrier__fp32"]' in source


def test_host_allreduce_builtin_variant_is_recorded_once():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            signal_buf_1 = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
            signal_1 = pld.window(signal_buf_1, [pld.world_size()], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            pld.tensor.allreduce(data, signal_1, op=pld.ReduceOp.Sum)
            return 0

    generated, cg = _lower_host_collectives(Prog)

    assert generated.count('callables["builtin.tensor.allreduce__sum__fp32"]') == 2, generated
    assert len(cg.get_builtin_next_level_specs()) == 1


def _finalize_chip_program_for_generate(program):
    """Apply codegen-entry scope passes omitted by the partial host-orch pipeline."""
    program = passes.derive_call_directions()(program)
    return passes.classify_iter_arg_carry()(passes.materialize_runtime_scopes()(program))


def test_backend_materializes_builtin_next_level_files(tmp_path):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return 0

    program = passes.materialize_comm_domain_scopes()(Prog)
    program = passes.lower_host_tensor_collectives()(program)
    program = passes.materialize_dist_tensor_ctx()(program)
    program = _finalize_chip_program_for_generate(program)
    files = pto_backend.generate(program, str(tmp_path), skip_ptoas=True)

    base = "next_levels/builtin.tensor.allreduce__sum__fp32"
    assert f"{base}/kernel_config.py" in files
    assert f"{base}/orchestration/builtin_tensor_allreduce__sum__fp32.cpp" in files
    assert f"{base}/kernels/aiv/builtin_tensor_allreduce__sum__fp32_kernel.cpp" in files

    entry_cpp = files[f"{base}/orchestration/builtin_tensor_allreduce__sum__fp32.cpp"]
    assert "builtin_tensor_allreduce__sum__fp32" in entry_cpp
    assert "submit_allreduce_kernel<ReduceOp::kSum>" in entry_cpp
    assert "orch_args.scalar<int16_t>(3)" in entry_cpp
    assert "params.launch_spec.set_block_num(core_num)" in entry_cpp
    assert "params.launch_spec.set_require_sync_start(true)" in entry_cpp
    assert ".expected_arg_count = 6" in entry_cpp

    kernel_config = files[f"{base}/kernel_config.py"]
    assert '"runtime": "tensormap_and_ringbuffer"' in kernel_config
    assert "aicpu_thread_num" not in kernel_config
    assert '"function_name": "aicpu_orchestration_entry"' in kernel_config
    assert '"signature": [_D.INOUT, _D.INOUT]' in kernel_config
    assert '"block_dim"' not in kernel_config

    kernel_cpp = files[f"{base}/kernels/aiv/builtin_tensor_allreduce__sum__fp32_kernel.cpp"]
    assert "platform_comm/comm_context.h" in kernel_cpp
    assert "data_tensor->ndims" in kernel_cpp
    assert "transfer_chunk" in kernel_cpp
    assert "acc_tile.SetValidShape(1, transfer_chunk)" in kernel_cpp
    assert "recv_tile.SetValidShape(1, transfer_chunk)" in kernel_cpp
    assert "acc_tile.SetValidShape(1, chunk)" in kernel_cpp
    assert "Global data_store_g" in kernel_cpp
    assert "TADD(acc_tile, acc_tile, recv_tile)" in kernel_cpp
    assert "get_block_idx(args)" in kernel_cpp
    assert "get_block_num(args)" in kernel_cpp
    assert "signal_tensor->ndims == 1 ? 1" in kernel_cpp
    assert "base += static_cast<int64_t>(active_blocks) * kTileCount" in kernel_cpp


@pytest.mark.parametrize(
    ("ascend_backend", "runtime", "name"),
    [
        (BackendType.Ascend910, passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, "tensormap_and_ringbuffer"),
        (BackendType.Ascend910, passes.RuntimeKind.HOST_BUILD_GRAPH, "host_build_graph"),
        (BackendType.Ascend950, passes.RuntimeKind.HOST_BUILD_GRAPH, "host_build_graph"),
    ],
    indirect=["ascend_backend"],
)
def test_every_next_level_reports_the_selected_runtime(tmp_path, ascend_backend, runtime, name):
    """All chip sub-builds in one distributed program must name the same runtime.

    The builtin collectives are materialized from templates rather than by the
    orchestration codegen, so they are a second, easily-missed place where the
    runtime name is written. ``_assemble_chip_callables`` rejects a
    ``next_levels/`` tree whose members disagree, which would make every
    distributed program using a collective unrunnable under a non-default
    runtime.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(pld.world_size() * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size()], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum)
            return 0

    program = passes.materialize_comm_domain_scopes()(Prog)
    program = passes.lower_host_tensor_collectives()(program)
    program = passes.materialize_dist_tensor_ctx()(program)
    program = _finalize_chip_program_for_generate(program)
    files = pto_backend.generate(program, str(tmp_path), skip_ptoas=True, runtime=runtime)

    configs = {
        path: text
        for path, text in files.items()
        if path.startswith("next_levels/") and path.endswith("/kernel_config.py")
    }
    # Both a user chip Orchestration and a template-materialized builtin, so the
    # test would still pass vacuously if either side were missing.
    # Both a user chip Orchestration and a template-materialized builtin, so the
    # test would still pass vacuously if either side were missing.
    assert len(configs) >= 2, f"expected a user chip and a builtin config, got {sorted(configs)}"
    for path, text in configs.items():
        assert f'"runtime": "{name}"' in text, f"{path} does not report runtime {name!r}"

    base = "next_levels/builtin.tensor.allreduce__sum__fp32"
    entry = files[f"{base}/orchestration/builtin_tensor_allreduce__sum__fp32.cpp"]
    assert "{{" not in entry
    assert entry.count("params.launch_spec.set_phase_anchor(true);") == int(name == "host_build_graph")


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_backend_950_materializes_allreduce_with_block_num_launch(tmp_path, ascend_backend):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(pld.world_size() * 4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [pld.world_size(), 4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)
            return 0

    program = passes.materialize_comm_domain_scopes()(Prog)
    program = passes.lower_host_tensor_collectives()(program)
    program = passes.materialize_dist_tensor_ctx()(program)
    program = _finalize_chip_program_for_generate(program)
    files = pto_backend.generate(program, str(tmp_path), skip_ptoas=True)

    base = "next_levels/builtin.tensor.allreduce__sum__fp32"
    entry_cpp = files[f"{base}/orchestration/builtin_tensor_allreduce__sum__fp32.cpp"]
    assert "params.launch_spec.set_block_num(core_num)" in entry_cpp


def test_host_allreduce_ring_builtin_codegen_uses_ring_next_level_callable_key():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(7 * 4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [7, 4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            data = pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
            self.chip_orch(data, device=0)
            return 0

    generated, cg = _lower_host_collectives(Prog)

    assert 'callables["builtin.tensor.allreduce_ring__sum__fp32"]' in generated, generated
    assert (
        'orch.submit_next_level_group(callables["builtin.tensor.allreduce_ring__sum__fp32"]' in generated
    ), generated
    assert "distributed_collectives" not in generated, generated

    specs = cg.get_builtin_next_level_specs()
    assert len(specs) == 1
    spec = specs[0]
    assert spec.op_name == "builtin.tensor.allreduce_ring"
    assert spec.variant == "builtin.tensor.allreduce_ring__sum__fp32"
    assert spec.entry_symbol == "builtin_tensor_allreduce_ring__sum__fp32"
    assert spec.template_dir == ":pypto.runtime.builtins.collectives.allreduce_ring"
    assert spec.template_vars == {
        "op_cpp": "ReduceOp::kSum",
        "dtype_cpp": "float",
        "launch_core_count_method": "set_block_num",
    }


def test_backend_materializes_ring_allreduce_builtin_next_level_files(tmp_path):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(self, data: pld.DistributedTensor[[SIZE], pl.FP32]):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(7 * 4 * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [7, 4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, device=r)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, mode="ring")
            return 0

    program = passes.materialize_comm_domain_scopes()(Prog)
    program = passes.lower_host_tensor_collectives()(program)
    program = passes.materialize_dist_tensor_ctx()(program)
    program = _finalize_chip_program_for_generate(program)
    files = pto_backend.generate(program, str(tmp_path), skip_ptoas=True)

    base = "next_levels/builtin.tensor.allreduce_ring__sum__fp32"
    assert f"{base}/kernel_config.py" in files
    assert '"block_dim"' not in files[f"{base}/kernel_config.py"]
    assert f"{base}/orchestration/builtin_tensor_allreduce_ring__sum__fp32.cpp" in files
    assert f"{base}/kernels/aiv/builtin_tensor_allreduce_ring__sum__fp32_kernel.cpp" in files

    entry_cpp = files[f"{base}/orchestration/builtin_tensor_allreduce_ring__sum__fp32.cpp"]
    assert "submit_allreduce_ring_kernel<ReduceOp::kSum, float>" in entry_cpp

    kernel_cpp = files[f"{base}/kernels/aiv/builtin_tensor_allreduce_ring__sum__fp32_kernel.cpp"]
    assert "RoundBarrier" in kernel_cpp
    assert "signal_rows" in kernel_cpp


# ---------------------------------------------------------------------------
# Dynamic-dim recovery preamble (issue #1873). A HOST orchestrator that slices a
# per-rank sub-tensor whose bound uses a ``pl.dynamic()`` dim must bind that dim
# from a runtime tensor shape at the top of the body — otherwise the bare symbol
# is a free name and executing ``host_orch`` raises ``NameError``. Mirrors the
# device-side ``_append_dynamic_dim_unpacking``, sharing
# ``collect_vars_from_shape_expr`` as the single source of truth.
# ---------------------------------------------------------------------------


def test_host_orch_binds_bare_dynamic_dims_from_shape():
    """Bare dynamic dims (``M``, ``N``) carried by a per-rank-sliced param are
    recovered from ``tensors["x"].shapes[<i>]`` before the loop references them."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            x: pl.Tensor[[M, N], pl.FP32],
            y: pl.Out[pl.Tensor[[M, N], pl.FP32]],
        ) -> pl.Tensor[[M, N], pl.FP32]:
            return y

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(
            self,
            x: pl.Tensor[[NRANKS, M, N], pl.FP32],
            y: pl.Out[pl.Tensor[[NRANKS, M, N], pl.FP32]],
        ):
            for r in pl.range(NRANKS):
                # Manually hoist the per-rank slices into AssignStmt position
                # (FlattenCallExpr does this in the full pipeline) so the slice
                # bounds can be matched against the symbolic source extents.
                x_r = x[r]
                y_r = y[r]
                self.chip(x_r, y_r, device=r)

    code = _lower(Prog)

    # Each dim is recovered from the first param that exposes it (``x``),
    # at the matching shape index.
    assert re.search(r'^\s*M = tensors\["x"\]\.shapes\[1\]\s*$', code, re.M), code
    assert re.search(r'^\s*N = tensors\["x"\]\.shapes\[2\]\s*$', code, re.M), code
    assert 'tensors["x"][r]' in code
    assert code.index('M = tensors["x"].shapes[1]') < code.index('tensors["x"][r]')


def test_host_orch_binds_composite_dynamic_dim_from_shape():
    """A composite dim ``NR * 64`` in a per-rank-sliced param is recovered by
    inverting the affine form to ``NR = (tensors["outputs"].shapes[2] // 64)``
    (regression for #1803). Integer ``//`` keeps the slice bound int-typed."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, o: pl.Out[pl.Tensor[[1, NR * 64], pl.FP32]]) -> pl.Tensor[[1, NR * 64], pl.FP32]:
            return o

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, outputs: pl.Out[pl.Tensor[[NRANKS, 1, NR * 64], pl.FP32]]):
            for r in pl.range(NRANKS):
                o_r = outputs[r]
                self.chip(o_r, device=r)

    code = _lower(Prog)

    assert re.search(r'^\s*NR = \(tensors\["outputs"\]\.shapes\[2\] // 64\)\s*$', code, re.M), code
    assert 'tensors["outputs"][r]' in code
    assert code.index("NR = (tensors") < code.index('tensors["outputs"][r]')


def test_barrier_preserves_real_signal_dependencies():
    """The signal orders publish, barrier and consume even when a CHIP body ignores it."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def publish(
            self,
            data: pld.DistributedTensor[[SIZE], pl.FP32],
            sig: pl.InOut[pld.DistributedTensor[[SIZE], pl.INT32]],
        ):
            return data

        @pl.function(type=pl.FunctionType.Orchestration)
        def consume(
            self, data: pld.DistributedTensor[[SIZE], pl.FP32], sig: pld.DistributedTensor[[SIZE], pl.INT32]
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(SIZE * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [SIZE], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                sig = pld.window(signal_buf, [SIZE], dtype=pl.INT32)
                self.publish(data, sig, worker=r)
            signal = pld.tensor.barrier(signal)
            for r in pl.range(pld.world_size()):
                self.consume(data, signal, worker=r)
            return 0

    code, _ = _lower_host_collectives(Prog)
    assert code.count(".add_tensor(") == 5
    # The final read uses Simpler's default INPUT tag.
    assert re.findall(r'\.add_tensor\(.*"signal_buf".*?_DTYPE_INT32\)(?:, _TENSOR_(\w+))?', code) == [
        "INOUT",
        "INOUT",
        "",
    ], code


def test_backend_materializes_barrier_next_level_files(tmp_path):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self, data: pld.DistributedTensor[[SIZE], pl.FP32], sig: pld.DistributedTensor[[SIZE], pl.INT32]
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(SIZE * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [SIZE], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, signal, device=r)
            pld.tensor.barrier(signal)
            return 0

    _assert_host_collective_next_level_files(
        Prog,
        tmp_path,
        variant="builtin.tensor.barrier__fp32",
        signature='"signature": [_D.INOUT]',
        kernel_snippet="TNOTIFY",
    )


def test_backend_materializes_broadcast_next_level_files(tmp_path):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self, data: pld.DistributedTensor[[SIZE], pl.FP32], sig: pld.DistributedTensor[[SIZE], pl.INT32]
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(SIZE * pl.INT32.get_byte())
            data = pld.window(data_buf, [SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [SIZE], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, signal, device=r)
            pld.tensor.broadcast(data, signal, root=0)
            return 0

    _assert_host_collective_next_level_files(
        Prog,
        tmp_path,
        variant="builtin.tensor.broadcast__root0__fp32",
        signature='"signature": [_D.INOUT, _D.INOUT]',
        kernel_snippet=(
            "kRoot = 0",
            "stage_tile.SetValidShape(1, chunk)",
            "recv_tile.SetValidShape(1, chunk)",
            "TSTORE(target_g, stage_tile)",
            "TSTORE(target_g, recv_tile)",
        ),
    )


@pytest.fixture
def reduce_scatter_kernel_cpp(tmp_path: Path) -> str:
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            data: pld.DistributedTensor[[4, SIZE], pl.FP32],
            sig: pld.DistributedTensor[[SIZE], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            data_buf = pld.alloc_window_buffer(4 * SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(SIZE * pl.INT32.get_byte())
            data = pld.window(data_buf, [4, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [SIZE], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(data, signal, device=r)
            pld.tensor.reduce_scatter(data, signal, op=pld.ReduceOp.Sum)
            return 0

    return _assert_host_collective_next_level_files(
        Prog,
        tmp_path,
        variant="builtin.tensor.reduce_scatter__sum__fp32",
        signature='"signature": [_D.INOUT, _D.INOUT]',
        kernel_snippet="TADD",
    )


def test_backend_materializes_reduce_scatter_next_level_files(reduce_scatter_kernel_cpp: str) -> None:
    kernel_cpp = reduce_scatter_kernel_cpp
    # The pinned PTO-ISA headers supply the CPU simulator cache primitives.
    assert not re.search(r"\bnamespace\s+cache_line_t\b", kernel_cpp)
    assert not re.search(r"\bvoid\s+(?:dsb|dcci)\s*\(", kernel_cpp)
    assert not re.search(r"#\s*(?:define|undef)\s+(?:dsb|dcci)\b", kernel_cpp)
    assert "cache_line_t::ENTIRE_DATA_CACHE" in kernel_cpp
    assert "cache_line_t::SINGLE_CACHE_LINE" in kernel_cpp
    assert "dsb(DSB_DDR)" in kernel_cpp


@pytest.mark.parametrize("platform", ["a2a3sim", "a5sim"])
def test_reduce_scatter_kernel_compiles_on_cpu_sim(
    tmp_path: Path, reduce_scatter_kernel_cpp: str, platform: str
) -> None:
    pytest.importorskip("simpler_setup")
    if shutil.which("g++-15") is None:
        pytest.skip("GCC 15 is required for the real CPU simulator compiler")
    from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

    source = tmp_path / "reduce_scatter.cpp"
    source.write_text(reduce_scatter_kernel_cpp, encoding="utf-8")
    # Match the generated runtime config to resolve tensor.h and the shared CommContext header.
    binary = KernelCompiler(platform).compile_incore(
        str(source), core_type="aiv", runtime_name="tensormap_and_ringbuffer", build_dir=str(tmp_path)
    )
    assert binary


def test_backend_materializes_allgather_next_level_files(tmp_path):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            stage: pld.DistributedTensor[[1, SIZE], pl.FP32],
            data: pld.DistributedTensor[[4, SIZE], pl.FP32],
            sig: pld.DistributedTensor[[4], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            stage_buf = pld.alloc_window_buffer(SIZE * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(4 * SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            stage = pld.window(stage_buf, [1, SIZE], dtype=pl.FP32)
            data = pld.window(data_buf, [4, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(stage, data, signal, device=r)
            pld.tensor.allgather(stage, data, signal)
            return 0

    _assert_host_collective_next_level_files(
        Prog,
        tmp_path,
        variant="builtin.tensor.allgather__fp32",
        signature='"signature": [_D.IN, _D.INOUT, _D.INOUT]',
        kernel_snippet="TPUT",
    )


def test_backend_materializes_all_to_all_next_level_files(tmp_path):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            stage: pld.DistributedTensor[[4, SIZE], pl.FP32],
            data: pld.DistributedTensor[[4, SIZE], pl.FP32],
            sig: pld.DistributedTensor[[4], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            stage_buf = pld.alloc_window_buffer(4 * SIZE * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(4 * SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            stage = pld.window(stage_buf, [4, SIZE], dtype=pl.FP32)
            data = pld.window(data_buf, [4, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(stage, data, signal, device=r)
            pld.tensor.all_to_all(stage, data, signal)
            return 0

    _assert_host_collective_next_level_files(
        Prog,
        tmp_path,
        variant="builtin.tensor.all_to_all__fp32",
        signature='"signature": [_D.IN, _D.INOUT, _D.INOUT]',
        kernel_snippet="TPUT",
    )


def test_backend_materializes_all_to_all_v_next_level_files(tmp_path):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            inp: pld.DistributedTensor[[8, SIZE], pl.FP32],
            data: pld.DistributedTensor[[8, SIZE], pl.FP32],
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
            counts: pld.DistributedTensor[[4, 1], pl.INT32],
            recv: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            counts_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            recv_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            inp = pld.window(input_buf, [8, SIZE], dtype=pl.FP32)
            data = pld.window(data_buf, [8, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4, 1], dtype=pl.INT32)
            counts = pld.window(counts_buf, [4, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [4, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(inp, data, signal, counts, recv, device=r)
            pld.tensor.all_to_all_v(inp, data, signal, counts, recv)
            return 0

    _assert_host_collective_next_level_files(
        Prog,
        tmp_path,
        variant="builtin.tensor.all_to_all_v__fp32",
        signature='"signature": [_D.IN, _D.INOUT, _D.INOUT, _D.IN, _D.INOUT]',
        kernel_snippet="TPUT",
    )


def test_host_all_to_all_v_builtin_variant_shared_across_max_recv():
    """Two host_orch all_to_all_v calls with different MAX_RECV (2 vs 4) emit
    ONE shared next-level variant: MAX_RECV is derived at kernel entry from
    the runtime nranks (target.shape[0] / nranks, see kernel.cpp.in), so the
    program-global variant key does not need to distinguish them — both call
    sites instantiate the same ``__fp32`` kernel."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            inp: pld.DistributedTensor[[8, SIZE], pl.FP32],
            data: pld.DistributedTensor[[8, SIZE], pl.FP32],
            sig: pld.DistributedTensor[[4, 1], pl.INT32],
            counts: pld.DistributedTensor[[4, 1], pl.INT32],
            recv: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            return data

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch2(
            self,
            inp: pld.DistributedTensor[[8, SIZE], pl.FP32],
            data: pld.DistributedTensor[[8, SIZE], pl.FP32],
            sig: pld.DistributedTensor[[2, 1], pl.INT32],
            counts: pld.DistributedTensor[[2, 1], pl.INT32],
            recv: pld.DistributedTensor[[2, 1], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            counts_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            recv_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            inp = pld.window(input_buf, [8, SIZE], dtype=pl.FP32)
            data = pld.window(data_buf, [8, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4, 1], dtype=pl.INT32)
            counts = pld.window(counts_buf, [4, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [4, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(inp, data, signal, counts, recv, device=r)
            pld.tensor.all_to_all_v(inp, data, signal, counts, recv)

            input_buf2 = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            data_buf2 = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            signal_buf2 = pld.alloc_window_buffer(2 * pl.INT32.get_byte())
            counts_buf2 = pld.alloc_window_buffer(2 * pl.INT32.get_byte())
            recv_buf2 = pld.alloc_window_buffer(2 * pl.INT32.get_byte())
            inp2 = pld.window(input_buf2, [8, SIZE], dtype=pl.FP32)
            data2 = pld.window(data_buf2, [8, SIZE], dtype=pl.FP32)
            signal2 = pld.window(signal_buf2, [2, 1], dtype=pl.INT32)
            counts2 = pld.window(counts_buf2, [2, 1], dtype=pl.INT32)
            recv2 = pld.window(recv_buf2, [2, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch2(inp2, data2, signal2, counts2, recv2, device=r)
            pld.tensor.all_to_all_v(inp2, data2, signal2, counts2, recv2)
            return 0

    generated, cg = _lower_host_collectives(Prog)

    assert 'callables["builtin.tensor.all_to_all_v__fp32"]' in generated, generated

    specs = cg.get_builtin_next_level_specs()
    variants = {spec.variant for spec in specs}
    assert variants == {"builtin.tensor.all_to_all_v__fp32"}, specs
    for spec in specs:
        assert "max_recv_cpp" not in spec.template_vars, spec


def test_host_all_to_all_v_builtin_variant_shared_across_core_num():
    """RFC #2521 K2: two host_orch all_to_all_v calls requesting different
    core_num (2 vs 4) emit ONE shared next-level variant — core_num is a
    runtime scalar, not baked into the variant key, so one compiled binary
    serves both requests without recompilation. That is only possible because
    the value flows as an IR argument and the entry derives B from it at
    launch time."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            inp: pld.DistributedTensor[[8, SIZE], pl.FP32],
            data: pld.DistributedTensor[[8, SIZE], pl.FP32],
            sig: pld.DistributedTensor[[4, 4], pl.INT32],
            counts: pld.DistributedTensor[[4, 1], pl.INT32],
            recv: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * 4 * pl.INT32.get_byte())
            counts_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            recv_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            inp = pld.window(input_buf, [8, SIZE], dtype=pl.FP32)
            data = pld.window(data_buf, [8, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4, 4], dtype=pl.INT32)
            counts = pld.window(counts_buf, [4, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [4, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(inp, data, signal, counts, recv, device=r)
            pld.tensor.all_to_all_v(inp, data, signal, counts, recv, core_num=2)

            input_buf2 = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            data_buf2 = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            signal_buf2 = pld.alloc_window_buffer(4 * 4 * pl.INT32.get_byte())
            counts_buf2 = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            recv_buf2 = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            inp2 = pld.window(input_buf2, [8, SIZE], dtype=pl.FP32)
            data2 = pld.window(data_buf2, [8, SIZE], dtype=pl.FP32)
            signal2 = pld.window(signal_buf2, [4, 4], dtype=pl.INT32)
            counts2 = pld.window(counts_buf2, [4, 1], dtype=pl.INT32)
            recv2 = pld.window(recv_buf2, [4, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(inp2, data2, signal2, counts2, recv2, device=r)
            pld.tensor.all_to_all_v(inp2, data2, signal2, counts2, recv2, core_num=4)
            return 0

    generated, cg = _lower_host_collectives(Prog)

    assert 'callables["builtin.tensor.all_to_all_v__fp32"]' in generated, generated
    # Both requested core_num values reach codegen as real scalar values —
    # neither is folded into the variant name or the template.
    assert ".add_scalar(2)" in generated, generated
    assert ".add_scalar(4)" in generated, generated

    specs = cg.get_builtin_next_level_specs()
    variants = {spec.variant for spec in specs}
    assert variants == {"builtin.tensor.all_to_all_v__fp32"}, specs
    for spec in specs:
        assert "core_num" not in spec.variant, spec


def test_host_all_to_all_v_entry_computes_b_and_launches_only_b(tmp_path):
    """RFC #2521 K2: the materialised entry owns the `L -> B` step and launches B.

    Built at P=4 (the signal's dim 0) with a requested limit L=10, so the frozen
    mapping gives B=(10//4)*4=8 and a signal at least 8 lanes wide is admissible.
    The numeric mapping itself is pinned by
    ``test_entry_cal_all_to_all_v_blocks_matches_the_rfc_table``, which compiles
    and runs this very function; what this test pins is that the entry is the
    single point that computes B — from `nranks` and `core_num`, using that same
    formula — and that both the signal-stride reject and the launch-width call
    consume `admitted_blocks` rather than the raw `core_num`, so a request of 10
    can never launch 10.
    """

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            inp: pld.DistributedTensor[[8, SIZE], pl.FP32],
            data: pld.DistributedTensor[[8, SIZE], pl.FP32],
            sig: pld.DistributedTensor[[4, 8], pl.INT32],
            counts: pld.DistributedTensor[[4, 1], pl.INT32],
            recv: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(8 * SIZE * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * 8 * pl.INT32.get_byte())
            counts_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            recv_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            inp = pld.window(input_buf, [8, SIZE], dtype=pl.FP32)
            data = pld.window(data_buf, [8, SIZE], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4, 8], dtype=pl.INT32)
            counts = pld.window(counts_buf, [4, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [4, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(inp, data, signal, counts, recv, device=r)
            pld.tensor.all_to_all_v(inp, data, signal, counts, recv, core_num=10)
            return 0

    program = passes.materialize_comm_domain_scopes()(Prog)
    program = passes.lower_host_tensor_collectives()(program)
    program = passes.materialize_dist_tensor_ctx()(program)
    program = _finalize_chip_program_for_generate(program)
    files = pto_backend.generate(program, str(tmp_path), skip_ptoas=True)

    entry_cpp = files[
        "next_levels/builtin.tensor.all_to_all_v__fp32/orchestration/builtin_tensor_all_to_all_v__fp32.cpp"
    ]

    # B is computed once, from the rank count and the requested limit ...
    assert "CalAllToAllVBlocks(nranks, core_num)" in entry_cpp, entry_cpp
    # ... with the frozen formula ...
    assert "l < p ? l : (l / p) * p" in entry_cpp, entry_cpp
    # ... and B — not L — is what gets validated and launched.
    assert "signal_stride < admitted_blocks" in entry_cpp, entry_cpp
    assert ".launch_spec." in entry_cpp and "(admitted_blocks)" in entry_cpp, entry_cpp
    # ... and both observables RFC #2521 frozen item #10 requires are reported,
    # by the one site that knows them.
    assert "requested_core_num=" in entry_cpp, entry_cpp
    assert "launched_core_num=" in entry_cpp, entry_cpp
    assert "active_lanes=" in entry_cpp, entry_cpp
    assert "lanes_per_peer=" in entry_cpp, entry_cpp


_RFC_2521_BLOCK_TABLE = (
    (8, 1, 1),
    (8, 7, 7),
    (8, 8, 8),
    (8, 10, 8),
    (8, 15, 8),
    (8, 16, 16),
    (16, 7, 7),
    (16, 16, 16),
)


def test_entry_cal_all_to_all_v_blocks_matches_the_rfc_table(tmp_path):
    """Run the entry's own ``CalAllToAllVBlocks`` against RFC #2521's table.

    The formula has exactly one implementation — the C++ one in
    ``entry.cpp.in`` — because the template is compiled standalone and cannot
    link against the compiler's sources. A Python transcription of it could
    drift from the code that ships without any test noticing, so this extracts
    the real function from the template, compiles it, and runs the frozen
    worked-example table through it.
    """
    template = (
        resources.files("pypto.runtime.builtins.collectives.all_to_all_v") / "templates" / "entry.cpp.in"
    )
    source = template.read_text(encoding="utf-8")
    match = re.search(r"^int32_t CalAllToAllVBlocks\(.*$", source, re.MULTILINE)
    assert match, "CalAllToAllVBlocks is no longer a one-line definition in entry.cpp.in"
    definition = match.group(0)
    assert "{{" not in definition, f"definition now needs template substitution: {definition}"

    candidates = (os.environ.get("CXX"), "g++-15", "g++", "c++")
    compiler = next((found for name in candidates if name and (found := shutil.which(name))), None)
    if compiler is None:
        pytest.skip("no C++ compiler available")

    cases = "\n".join(
        f"  if (CalAllToAllVBlocks({p}, {req_l}) != {b}) "
        f'{{ std::printf("%d %d\\n", {p}, {req_l}); ok = false; }}'
        for p, req_l, b in _RFC_2521_BLOCK_TABLE
    )
    program = f"""#include <cstdint>
#include <cstdio>
{definition}
int main() {{
  bool ok = true;
{cases}
  return ok ? 0 : 1;
}}
"""
    src = tmp_path / "cal_blocks.cpp"
    src.write_text(program, encoding="utf-8")
    binary = tmp_path / "cal_blocks"
    build = subprocess.run(
        [compiler, "-std=c++17", str(src), "-o", str(binary)], capture_output=True, text=True, check=False
    )
    assert build.returncode == 0, f"entry formula does not compile standalone:\n{build.stderr}"

    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, (
        "the entry's CalAllToAllVBlocks disagrees with RFC #2521's worked-example table "
        f"for these (P, L) pairs:\n{run.stdout}"
    )


# Lane geometry (RFC #2521 K3). Same discipline as the admission-formula test
# above: the kernel template is the only implementation of this mapping, so the
# properties are checked by compiling and running the kernel's own statements
# rather than a Python transcription of them.
_GEOMETRY_ANCHOR = "int32_t lanes_per_peer = active_blocks >= nranks ? active_blocks / nranks : 0;"
_PEER_LANE_ANCHOR = "int32_t peer_of_block = lanes_per_peer > 0 ? block_idx / lanes_per_peer : 0;"
_SLICE_ANCHOR = (
    "int64_t lane_elems = ((valid_numel + lanes_per_peer * align_elem - 1) / "
    "(lanes_per_peer * align_elem)) * align_elem;"
)

# (P, B): admitted widths the entry can produce, plus the B < P stride regime.
_GEOMETRY_POINTS = ((8, 8), (8, 16), (16, 16), (4, 8), (4, 4), (2, 8), (4, 2), (8, 4))
# (valid_numel, K, align_elem): payloads smaller than K, ragged divisions, and
# the RFC #2521 32-byte interior boundary rule (INT8: 32, FP16/BF16: 16, FP32: 8 elements).
_SLICE_POINTS = (
    (0, 2, 8),
    (1, 1, 8),
    (2, 4, 8),
    (10, 3, 8),
    (9, 3, 8),
    (7, 4, 8),
    (100, 7, 8),
    (4096, 2, 8),
    (13, 4, 16),
    (36, 2, 32),
    (64, 3, 32),
)


def _extract_kernel_statements(source: str, anchor: str, count: int) -> str:
    """Take ``count`` consecutive statements from the kernel body at ``anchor``."""
    lines = source.splitlines()
    start = next((i for i, line in enumerate(lines) if line.strip() == anchor), None)
    assert start is not None, f"kernel.cpp.in no longer contains the anchor: {anchor}"
    block = "\n".join(line.strip() for line in lines[start : start + count])
    assert "{{" not in block, f"extracted block needs template substitution:\n{block}"
    return block


def _run_kernel_lane_probe(tmp_path):
    """Compile the kernel's own geometry and slice statements, and run them."""
    template = (
        resources.files("pypto.runtime.builtins.collectives.all_to_all_v") / "templates" / "kernel.cpp.in"
    )
    source = template.read_text(encoding="utf-8")
    geometry = _extract_kernel_statements(source, _GEOMETRY_ANCHOR, 1)
    peer_lane = _extract_kernel_statements(source, _PEER_LANE_ANCHOR, 2)
    slice_stmts = _extract_kernel_statements(source, _SLICE_ANCHOR, 5)

    geometry_cases = "\n".join(
        f"  for (int32_t i = 0; i < {b}; ++i) emit_geometry({p}, {b}, i);" for p, b in _GEOMETRY_POINTS
    )
    slice_cases = "\n".join(f"  emit_slices({valid}, {k}, {align});" for valid, k, align in _SLICE_POINTS)
    program = f"""#include <cstdint>
#include <cstdio>

static void emit_geometry(int32_t nranks, int32_t active_blocks, int32_t block_idx) {{
{geometry}
{peer_lane}
  std::printf("geo %d %d %d %d %d %d\\n", nranks, active_blocks, block_idx, lanes_per_peer,
              peer_of_block, lane_in_group);
}}

static void emit_slices(int64_t valid_numel, int32_t lanes_per_peer, int64_t align_elem) {{
  for (int32_t lane_in_group = 0; lane_in_group < lanes_per_peer; ++lane_in_group) {{
{slice_stmts}
    std::printf("slice %lld %d %lld %d %lld %lld\\n", static_cast<long long>(valid_numel),
                lanes_per_peer, static_cast<long long>(align_elem), lane_in_group,
                static_cast<long long>(begin), static_cast<long long>(end));
  }}
}}

int main() {{
{geometry_cases}
{slice_cases}
  return 0;
}}
"""
    candidates = (os.environ.get("CXX"), "g++-15", "g++", "c++")
    compiler = next((found for name in candidates if name and (found := shutil.which(name))), None)
    if compiler is None:
        pytest.skip("no C++ compiler available")

    src = tmp_path / "lane_probe.cpp"
    src.write_text(program, encoding="utf-8")
    binary = tmp_path / "lane_probe"
    build = subprocess.run(
        [compiler, "-std=c++17", str(src), "-o", str(binary)], capture_output=True, text=True, check=False
    )
    assert build.returncode == 0, f"kernel lane statements do not compile standalone:\n{build.stderr}"
    run = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert run.returncode == 0, run.stderr

    geometry_rows: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    slice_rows: dict[tuple[int, int, int], list[tuple[int, int]]] = {}
    for line in run.stdout.splitlines():
        kind, *fields = line.split()
        values = [int(f) for f in fields]
        if kind == "geo":
            nranks, blocks, _idx, k, peer, lane = values
            geometry_rows.setdefault((nranks, blocks), []).append((k, peer, lane))
        else:
            valid, k, align, _lane, begin, end = values
            slice_rows.setdefault((valid, k, align), []).append((begin, end))
    return geometry_rows, slice_rows


def test_kernel_lane_geometry_is_a_bijection_over_admitted_blocks(tmp_path):
    """Every admitted block owns exactly one (peer, lane), and together they tile P x K.

    Two blocks sharing a (peer, lane) would push the same sub-range twice and
    leave another unsent; a gap would silently drop payload.
    """
    geometry_rows, _ = _run_kernel_lane_probe(tmp_path)
    for (nranks, blocks), rows in geometry_rows.items():
        k = rows[0][0]
        assert all(row[0] == k for row in rows), f"P={nranks} B={blocks}: K is not uniform"
        if blocks < nranks:
            # Stride regime: no lanes; the kernel walks the peer set in its own loop.
            assert k == 0, f"P={nranks} B={blocks}: expected K == 0"
            assert all(row[1:] == (0, 0) for row in rows), f"P={nranks} B={blocks}"
            continue
        assert k == blocks // nranks, f"P={nranks} B={blocks}: K={k}"
        pairs = [(peer, lane) for _k, peer, lane in rows]
        assert len(set(pairs)) == len(pairs), f"P={nranks} B={blocks}: two blocks share a (peer, lane)"
        assert set(pairs) == {(p, lane) for p in range(nranks) for lane in range(k)}, (
            f"P={nranks} B={blocks}: blocks do not tile peer x lane"
        )


def test_kernel_lane_slice_partitions_each_peers_payload(tmp_path):
    """The K lane ranges tile [0, valid_numel); every non-empty lane starts 32-byte aligned."""
    _, slice_rows = _run_kernel_lane_probe(tmp_path)
    for (valid, k, align), parts in slice_rows.items():
        assert len(parts) == k
        assert parts[0][0] == 0, f"valid={valid} K={k}: first lane does not start at 0"
        for (_begin, end), (next_begin, _next_end) in zip(parts, parts[1:]):
            assert end == next_begin, f"valid={valid} K={k}: lanes are not adjacent"
        for begin, end in parts:
            assert 0 <= begin <= end <= valid, f"valid={valid} K={k}: bad range ({begin}, {end})"
            if end > begin:
                assert begin % align == 0, (
                    f"valid={valid} K={k}: lane start {begin} is not {align}-element aligned "
                    "(RFC #2521 32-byte interiors)"
                )
        assert parts[-1][1] == valid, f"valid={valid} K={k}: last lane does not reach the payload end"


def test_kernel_lane_slice_worked_examples(tmp_path):
    """Aligned interior, ragged final tail, and a payload smaller than K so trailing lanes send nothing."""
    _, slice_rows = _run_kernel_lane_probe(tmp_path)
    assert slice_rows[(10, 3, 8)] == [(0, 8), (8, 10), (10, 10)]
    assert slice_rows[(36, 2, 32)] == [(0, 32), (32, 36)]
    assert slice_rows[(64, 3, 32)] == [(0, 32), (32, 64), (64, 64)]
    assert slice_rows[(2, 4, 8)] == [(0, 2), (2, 2), (2, 2), (2, 2)]


def _assert_host_collective_next_level_files(
    program_cls: ir.Program,
    tmp_path: Path,
    variant: str,
    signature: str,
    kernel_snippet: str | tuple[str, ...],
) -> str:
    program = passes.materialize_comm_domain_scopes()(program_cls)
    program = passes.lower_host_tensor_collectives()(program)
    program = passes.materialize_dist_tensor_ctx()(program)
    program = _finalize_chip_program_for_generate(program)
    files = pto_backend.generate(program, str(tmp_path), skip_ptoas=True)

    entry = variant.replace(".", "_")
    base = f"next_levels/{variant}"
    assert f"{base}/kernel_config.py" in files
    assert f"{base}/orchestration/{entry}.cpp" in files
    assert f"{base}/kernels/aiv/{entry}_kernel.cpp" in files

    kernel_config = files[f"{base}/kernel_config.py"]
    # The CHIP entry and its inner core can have different tensor orders.
    assert signature in kernel_config.partition("KERNELS =")[0]

    kernel_cpp = files[f"{base}/kernels/aiv/{entry}_kernel.cpp"]
    snippets = (kernel_snippet,) if isinstance(kernel_snippet, str) else kernel_snippet
    for snippet in snippets:
        assert snippet in kernel_cpp
    return kernel_cpp


@pytest.mark.parametrize(
    ("package_name", "variant"),
    [
        ("allreduce", "builtin.tensor.allreduce__sum__fp32"),
        ("allreduce_ring", "builtin.tensor.allreduce_ring__sum__fp32"),
        ("barrier", "builtin.tensor.barrier__fp32"),
        ("broadcast", "builtin.tensor.broadcast__root0__fp32"),
        ("reduce_scatter", "builtin.tensor.reduce_scatter__sum__fp32"),
        ("allgather", "builtin.tensor.allgather__fp32"),
        ("all_to_all", "builtin.tensor.all_to_all__fp32"),
        ("all_to_all_v", "builtin.tensor.all_to_all_v__fp32"),
    ],
)
def test_host_collective_builtin_template_package_exists(package_name, variant):
    """Each host collective builtin must ship a template package under collectives/."""
    root = resources.files("pypto.runtime.builtins.collectives") / package_name
    templates = root / "templates"
    assert templates.is_dir(), f"missing templates/ for {package_name}"
    for name in ("entry.cpp.in", "kernel.cpp.in", "kernel_config.py.in"):
        assert (templates / name).is_file(), f"missing {name} in {package_name}"
    kernel_config = (templates / "kernel_config.py.in").read_text()
    assert '"runtime": "{{runtime}}"' in kernel_config
    assert "aicpu_thread_num" not in kernel_config
    assert (root / "__init__.py").is_file(), f"missing __init__.py in {package_name}"
    assert variant.startswith("builtin.tensor."), variant


# ---------------------------------------------------------------------------
#  IfStmt phi codegen (issue #2180)
# ---------------------------------------------------------------------------


def test_if_cross_branch_phi_yields_tensors() -> None:
    """Tensor phi emitted by ConvertToSSA for a cross-branch diverging variable
    is yielded via ``tensors[...]`` assignments, not bare Python names (issue #2180)."""
    SIZE = 4
    P = 2

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def identity(self, x: pl.Tensor[[SIZE, SIZE], pl.FP32]) -> pl.Tensor[[SIZE, SIZE], pl.FP32]:
            return x

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_run(self, x: pl.Tensor[[SIZE, SIZE], pl.FP32]) -> pl.Tensor[[SIZE, SIZE], pl.FP32]:
            return self.identity(x)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self, x: pl.Tensor[[SIZE, SIZE], pl.FP32], zero: pl.Tensor[[SIZE, SIZE], pl.FP32]):
            for r in pl.range(P):
                if r == 0:
                    boundary = zero
                else:
                    boundary = self.chip_run(x, worker=r)
                self.chip_run(boundary, worker=r)

    code = _lower(Prog, convert_to_ssa=True)

    # Sanity check: the generated Python must be syntactically valid.
    compile(code, "<host_orch>", "exec")

    # Locate the ``if`` line via line-anchored regex (avoids false matches
    # on substrings within comments, identifiers, or guard lines).
    lines = code.splitlines()
    if_idx = None
    for i, line in enumerate(lines):
        if re.search(r"^\s*if\s+.*:\s*$", line):
            if_idx = i
            break
    assert if_idx is not None, f"No if statement found in generated code:\n{code}"

    # Find the matching ``else:`` at the same indent level.
    if_indent = len(lines[if_idx]) - len(lines[if_idx].lstrip())
    else_idx = None
    for i in range(if_idx + 1, len(lines)):
        stripped = lines[i].lstrip()
        if stripped.startswith("else:") and (len(lines[i]) - len(stripped)) == if_indent:
            else_idx = i
            break
    assert else_idx is not None, f"No else at indent level {if_indent} in generated code:\n{code}"

    then_block = "\n".join(lines[if_idx + 1 : else_idx])
    else_block = "\n".join(lines[else_idx + 1 :])

    # Both branches must emit a tensors-based phi assignment so the merged
    # scope has a single ``tensors["boundary__phi_v<...>"]`` entry.
    phi_yield_pat = r'tensors\["boundary__phi_v\d+"\]\s*=\s*tensors\["[^"]+"\]'
    assert re.search(phi_yield_pat, then_block), (
        "Then-branch must yield tensor phi via tensors[...] = tensors[...]:\n" + code
    )
    assert re.search(phi_yield_pat, else_block), (
        "Else-branch must yield tensor phi via tensors[...] = tensors[...]:\n" + code
    )

    # No bare-Python-name tensor assignment in the then-branch (the bug was
    # ``boundary__ssa_v0 = zero__ssa_v0`` which raised NameError).
    assert not re.search(r"boundary__ssa_v\d+\s*=.*\w+__ssa", then_block), (
        "Then-branch must not contain bare Python tensor assignments:\n" + code
    )


def test_host_window_without_urma_uses_domain_context():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, x: pld.DistributedTensor[[64], pl.FP32]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            buf = pld.alloc_window_buffer(256, memory_source="host")
            table = pld.window(buf, [64], dtype=pl.FP32)
            self.chip(table, device=0)

    code = _lower(Prog)
    compile(code, "host_domain.py", "exec")
    assert "memory_source=AddressSpace.HOST" in code
    assert "workspace_engines" not in code
    assert "_requires_sdma" not in code
    assert ".add_domain_context(__comm_d0, __comm_d0_ranks[0])" in code
    assert "host._requires_host_domain = True" in code
    assert "validate_host_domain_runtime" not in code


@pytest.mark.parametrize("key", ["engram_l1", 'table"\\\nkey', "table_\u8868_\x01\x7f"])
def test_host_window_initializer_is_only_a_runtime_binding(key, monkeypatch):
    # Reproduce the compiler-only CI environment even when Simpler is installed.
    monkeypatch.setitem(sys.modules, "simpler", None)
    monkeypatch.setitem(sys.modules, "simpler.task_interface", None)

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, x: pld.DistributedTensor[[17], pl.FP32]):
            pass

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            buf = pld.alloc_window_buffer(68, memory_source="host", init=key)
            table = pld.window(buf, [17], dtype=pl.FP32)
            self.chip(table, device=0)

    code = _lower(Prog)
    compile(code, "host_init.py", "exec")
    # Decode the emitted metadata without executing module imports: codegen UTs
    # must work without Simpler installed, including for escaped source keys.
    source_keys = [
        ast.literal_eval(stmt.value)
        for stmt in ast.parse(code).body
        if isinstance(stmt, ast.Assign)
        and any(ast.unparse(target) == "host._window_source_keys" for target in stmt.targets)
    ]
    assert source_keys == [(key,)]
    assert 'initializer=_window_sources["comm_d0"]' in code
    assert "host._window_bindings" in code
    assert '"buf",' in code
    assert "count=68," in code
    assert "open(" not in code


@pytest.mark.parametrize(
    ("ascend_backend", "source", "needs_sdma"),
    [
        (BackendType.Ascend910, "host", True),
        (BackendType.Ascend910, "device", False),
        (BackendType.Ascend950, "host", False),
    ],
    indirect=["ascend_backend"],
)
def test_internal_peer_read_sdma_default_pipeline(tmp_path, ascend_backend, source, needs_sdma):
    """A remote load without prefetch requests both domain and worker resources on A2/A3 Host."""

    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def read(
            self, x: pld.DistributedTensor[[1, 64], pl.FP32], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]
        ) -> pl.Tensor[[1, 64], pl.FP32]:
            peer = 1 - pld.rank(pld.get_comm_ctx(x))
            tile = pld.tile.remote_load(x, peer, [0, 0], [1, 64])
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self, x: pld.DistributedTensor[[1, 64], pl.FP32], out: pl.Out[pl.Tensor[[1, 64], pl.FP32]]
        ) -> pl.Tensor[[1, 64], pl.FP32]:
            return self.read(x, out)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, out: pl.Out[pl.Tensor[[2, 1, 64], pl.FP32]]):
            buf = pld.alloc_window_buffer(256, memory_source=source)
            table = pld.window(buf, [1, 64], dtype=pl.FP32)
            for rank in pl.range(2):
                self.chip(table, out[rank], worker=rank)

    result = ir.compile(
        Program,
        output_dir=str(tmp_path),
        backend_type=ascend_backend,
        execution_mode=ExecutionMode.ONBOARD,
        distributed_config=ir.DistributedConfig(device_ids=[0, 1]),
        skip_ptoas=True,
    )
    code = (result.output_dir / "orchestration" / "host_orch.py").read_text()
    assert ('workspace_engines=("sdma",)' in code) == needs_sdma
    assert ("host._requires_sdma = True" in code) == needs_sdma


@pytest.mark.parametrize("use_urma", [False, True])
def test_host_peer_mte_through_chip_call(use_urma):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def read(
            self,
            x: pld.DistributedTensor[[1, 64], pl.FP32],
            out: pl.Out[pld.DistributedTensor[[1, 64], pl.FP32]],
        ):
            if use_urma:
                session = pld.system.make_session(pld.get_comm_ctx(x))
                _, event = pld.tensor.get_async(out, 1, x, session)
                pld.system.defer_wait_event(event)
            pld.tensor.get(out, 1, x)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            x: pld.DistributedTensor[[1, 64], pl.FP32],
            out: pl.Out[pld.DistributedTensor[[1, 64], pl.FP32]],
        ):
            self.read(x, out)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            buf = pld.alloc_window_buffer(256, memory_source="host")
            out_buf = pld.alloc_window_buffer(256)
            table = pld.window(buf, [1, 64], dtype=pl.FP32)
            out = pld.window(out_buf, [1, 64], dtype=pl.FP32)
            self.chip(table, out, device=0)

    # Both transfers address the same Host domain's remote rank.
    program = passes.simplify()(Prog)
    if use_urma:
        with pytest.raises(ValueError, match="cannot combine URMA async transfers with MTE"):
            _lower(program)
        return
    code = _lower(program)
    compile(code, "host_peer_access.py", "exec")
    assert "memory_source=AddressSpace.HOST" in code
    assert code.count('workspace_engines=("urma",)') == (2 if use_urma else 0)
    assert ".add_domain_context(__comm_d0, __comm_d0_ranks[0])" in code


def test_host_local_window_can_share_chip_with_device_peer_access():
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def read(
            self,
            local: pld.DistributedTensor[[1, 64], pl.FP32],
            peer: pld.DistributedTensor[[1, 64], pl.FP32],
        ):
            pld.tensor.get(local, 1, peer)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            local: pld.DistributedTensor[[1, 64], pl.FP32],
            peer: pld.DistributedTensor[[1, 64], pl.FP32],
        ):
            self.read(local, peer)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            host_buf = pld.alloc_window_buffer(256, memory_source="host")
            device_buf = pld.alloc_window_buffer(256)
            local = pld.window(host_buf, [1, 64], dtype=pl.FP32)
            peer = pld.window(device_buf, [1, 64], dtype=pl.FP32)
            for rank in pl.range(2):
                self.chip(local, peer, device=rank)

    code = _lower(Prog)
    assert code.count("orch.get_or_allocate_domain(") == 2
    assert code.count("memory_source=AddressSpace.HOST") == 1
    assert "sdma" not in code


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
def test_host_collective_allows_peer_mte_before_builtin_lowering(ascend_backend):
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(self, signal: pld.DistributedTensor[[64], pl.INT32]):
            return signal

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            buf = pld.alloc_window_buffer(256, memory_source="host")
            signal = pld.window(buf, [64], dtype=pl.INT32)
            for rank in pl.range(2):
                self.chip(signal, device=rank)
            pld.tensor.barrier(signal)

    code, _ = _lower_host_collectives(Prog)
    compile(code, "host_collective.py", "exec")
    assert "memory_source=AddressSpace.HOST" in code
    # A barrier's signal needs mapped peers, even before lowering the builtin.
    if ascend_backend == BackendType.Ascend910:
        assert 'workspace_engines=("sdma",)' in code
        assert "host._requires_sdma = True" in code
    else:
        assert "workspace_engines" not in code
        assert "_requires_sdma" not in code


@pytest.mark.parametrize("indexed", [False, True], ids=["all_to_all_v", "indexed_all_to_all_v"])
@pytest.mark.parametrize("host_operand", ["input", "target", "signal", "send_counts", "recv_counts"])
def test_l2_collective_allows_host_peer_access_after_builtin_lowering(indexed, host_operand):
    """Host backing does not force URMA or reject builtins that also use MTE."""
    input_source = "host" if host_operand == "input" else "device"
    target_source = "host" if host_operand == "target" else "device"
    signal_source = "host" if host_operand == "signal" else "device"
    counts_source = "host" if host_operand == "send_counts" else "device"
    recv_source = "host" if host_operand == "recv_counts" else "device"

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            inp: pld.DistributedTensor[[8, 64], pl.FP32],
            counts: pld.DistributedTensor[[2, 1], pl.INT32],
            index: pl.Tensor[[2, 4], pl.INT32],
            target: pl.InOut[pld.DistributedTensor[[8, 64], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
            recv: pl.InOut[pld.DistributedTensor[[2, 1], pl.INT32]],
        ):
            if indexed:
                pld.tensor.indexed_all_to_all_v(inp, target, signal, counts, recv, index, core_num=1)
            else:
                pld.tensor.all_to_all_v(inp, target, signal, counts, recv, core_num=1)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, index: pl.Tensor[[2, 4], pl.INT32]):
            input_buf = pld.alloc_window_buffer(2048, memory_source=input_source)
            target_buf = pld.alloc_window_buffer(2048, memory_source=target_source)
            signal_buf = pld.alloc_window_buffer(8, memory_source=signal_source)
            counts_buf = pld.alloc_window_buffer(8, memory_source=counts_source)
            recv_buf = pld.alloc_window_buffer(8, memory_source=recv_source)
            for rank in pl.range(2):
                inp = pld.window(input_buf, [8, 64], dtype=pl.FP32)
                target = pld.window(target_buf, [8, 64], dtype=pl.FP32)
                signal = pld.window(signal_buf, [2, 1], dtype=pl.INT32)
                counts = pld.window(counts_buf, [2, 1], dtype=pl.INT32)
                recv = pld.window(recv_buf, [2, 1], dtype=pl.INT32)
                self.chip(inp, counts, index, target, signal, recv, device=rank)

    # Fold the captured variant selector, then reproduce the production ordering:
    # L2 collectives become builtins before domains and context are materialized.
    program = passes.simplify()(Prog)
    program = passes.normalize_return_order()(program)
    program = passes.lower_l2_tensor_collectives()(program)
    code = _lower(program)
    compile(code, "host_l2_collective.py", "exec")
    assert code.count("memory_source=AddressSpace.HOST") == 1
    assert ('workspace_engines=("urma",)' in code) == indexed


def _primitive_engine_program(
    mte_op,
    async_op,
    *,
    local_peer,
    same_domain,
    memory_source="host",
    submit=False,
    window_local=False,
    rank_count=2,
    same_buffer=False,
    enable_engines=True,
):
    mte_source = memory_source if same_domain else ("device" if memory_source == "host" else "host")
    async_get = async_op == "get"
    session_only = async_op == "make_session"
    use_rank_peer = local_peer and rank_count != 1
    async_peer = 0 if rank_count == 1 else 1
    mte_get = mte_op == "get"
    mte_put = mte_op == "put"
    mte_load = mte_op == "remote_load"

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def transfers(
            self,
            async_window: pld.DistributedTensor[[1, 64], pl.FP32],
            mte_window: pld.DistributedTensor[[1, 64], pl.FP32],
            local: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
        ) -> pl.Tensor[[1, 64], pl.FP32]:
            # Query another slot in the same domain. Explicit local rank and
            # single-rank peer zero must still reject mixed primitives.
            ctx = pld.get_comm_ctx(async_window)
            rank = pld.rank(ctx)
            if use_rank_peer:
                peer = rank
            else:
                peer = pl.const(async_peer, pl.INT32)
            if enable_engines:
                if session_only:
                    _session = pld.system.make_session(ctx)
                else:
                    session = pld.system.make_session(ctx)
                    if async_get:
                        if window_local:
                            mte_window, event = pld.tensor.get_async(
                                mte_window, async_peer, async_window, session
                            )
                        else:
                            local, event = pld.tensor.get_async(local, async_peer, async_window, session)
                    elif window_local:
                        _, event = pld.tensor.put_async(async_window, async_peer, mte_window, session)
                    else:
                        _, event = pld.tensor.put_async(async_window, async_peer, local, session)
                    pld.system.defer_wait_event(event, session)
                if mte_get:
                    pld.tensor.get(local, peer, mte_window)
                elif mte_put:
                    pld.tensor.put(mte_window, peer, local)
                elif mte_load:
                    tile = pld.tile.remote_load(mte_window, peer, [0, 0], [1, 64])
                    local = pl.tile.store(tile, [0, 0], local)
                else:
                    pld.tensor.remote_store(local, mte_window, peer, [0, 0])
            return local

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            async_window: pld.DistributedTensor[[1, 64], pl.FP32],
            mte_window: pld.DistributedTensor[[1, 64], pl.FP32],
            local: pl.InOut[pl.Tensor[[1, 64], pl.FP32]],
        ) -> pl.Tensor[[1, 64], pl.FP32]:
            if submit:
                with pl.manual_scope():
                    local, _tid = pl.submit(self.transfers, async_window, mte_window, local)
            else:
                local = self.transfers(async_window, mte_window, local)
            return local

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, local: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]):
            async_buf = pld.alloc_window_buffer(256, memory_source=memory_source)
            mte_buf = pld.alloc_window_buffer(256, memory_source=mte_source)
            for rank in pl.range(rank_count):
                async_window = pld.window(async_buf, [1, 64], dtype=pl.FP32)
                mte_window = pld.window(mte_buf, [1, 64], dtype=pl.FP32)
                local = self.chip(async_window, mte_window, local, device=rank)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_shared(self, local: pl.InOut[pl.Tensor[[1, 64], pl.FP32]]):
            buf = pld.alloc_window_buffer(256, memory_source=memory_source)
            for rank in pl.range(rank_count):
                async_window = pld.window(buf, [1, 64], dtype=pl.FP32)
                mte_window = pld.window(buf, [1, 64], dtype=pl.FP32)
                local = self.chip(async_window, mte_window, local, device=rank)

    excluded = "host" if same_buffer else "host_shared"
    selected = ir.Program([f for f in Prog.functions.values() if f.name != excluded], "engines", Prog.span)
    program = passes.convert_to_ssa()(selected)
    program = passes.simplify()(program)
    return passes.normalize_return_order()(program)


@pytest.mark.parametrize("mte_op", ["get", "put", "remote_load", "remote_store"])
@pytest.mark.parametrize("async_op", ["get", "put"])
@pytest.mark.parametrize("memory_source", ["host", "device"])
@pytest.mark.parametrize("local_peer", [False, True])
@pytest.mark.parametrize("same_buffer", [False, True])
def test_primitive_engines_split_buffers_or_reject_aliases(
    mte_op, async_op, memory_source, local_peer, same_buffer
):
    program = _primitive_engine_program(
        mte_op,
        async_op,
        local_peer=local_peer,
        same_domain=True,
        memory_source=memory_source,
        same_buffer=same_buffer,
    )
    if same_buffer:
        # Two views of one allocation cannot be separated by domain grouping.
        with pytest.raises(ValueError, match="Communication buffer.*cannot combine URMA.*MTE"):
            _lower(program)
    else:
        code = _lower(program)
        assert code.count("orch.get_or_allocate_domain(") == 2
        assert code.count('workspace_engines=("urma",)') == 1
        assert 'workspace_engines=("mte",)' not in code


@pytest.mark.parametrize("mte_op", ["get", "put", "remote_load", "remote_store"])
@pytest.mark.parametrize("async_op", ["get", "put"])
def test_primitive_remote_engines_different_domains(mte_op, async_op):
    program = _primitive_engine_program(mte_op, async_op, local_peer=False, same_domain=False)
    code = _lower(program)
    assert code.count("orch.get_or_allocate_domain(") == 2


@pytest.mark.parametrize("async_op", ["get", "put"])
@pytest.mark.parametrize("same_domain", [False, True])
def test_async_local_window_does_not_require_remote_urma(async_op, same_domain):
    # The async local operand is also the MTE remote operand. Only the async
    # peer's domain requires URMA; get_async's result preserves window lineage.
    program = _primitive_engine_program(
        "get", async_op, local_peer=False, same_domain=same_domain, window_local=True
    )
    code = _lower(program)
    domains = re.findall(r"__comm_d\d+ = orch\.get_or_allocate_domain\((.*?)retain_after_run=", code, re.S)
    assert len(domains) == 2
    (urma,) = [domain for domain in domains if 'workspace_engines=("urma",)' in domain]
    assert 'name="async_buf__ssa_v0"' in urma
    assert 'name="mte_buf__ssa_v0"' not in urma


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_get_async_requires_urma_only_on_source(tmp_path):
    @pl.program
    class P:
        @pl.function(type=pl.FunctionType.InCore)
        def fetch(
            self,
            src: pld.DistributedTensor[[32], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[32], pl.FP32]],
            external_dst: pl.InOut[pld.DistributedTensor[[32], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[1], pl.INT32]],
        ) -> tuple[
            pld.DistributedTensor[[32], pl.FP32],
            pld.DistributedTensor[[32], pl.FP32],
            pld.DistributedTensor[[1], pl.INT32],
        ]:
            ctx = pld.get_comm_ctx(src)
            peer = 1 - pld.rank(ctx)
            session = pld.system.make_session(ctx)
            after, event = pld.tensor.get_async(dst, peer, src, session)
            pld.system.defer_wait_event(event)
            external, external_event = pld.tensor.get_async(external_dst, peer, src, session)
            pld.system.defer_wait_event(external_event)
            pld.system.notify(signal, peer=peer, offsets=[0], value=1, op=pld.NotifyOp.Set)
            return after, external, signal

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            src: pld.DistributedTensor[[32], pl.FP32],
            dst: pl.InOut[pld.DistributedTensor[[32], pl.FP32]],
            external_dst: pl.InOut[pld.DistributedTensor[[32], pl.FP32]],
            signal: pl.InOut[pld.DistributedTensor[[1], pl.INT32]],
        ) -> tuple[
            pld.DistributedTensor[[32], pl.FP32],
            pld.DistributedTensor[[32], pl.FP32],
            pld.DistributedTensor[[1], pl.INT32],
        ]:
            return self.fetch(src, dst, external_dst, signal)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, external_dst: pl.InOut[pld.DistributedTensor[[32], pl.FP32]]):
            src_buf = pld.alloc_window_buffer(128)
            dst_buf = pld.alloc_window_buffer(128)
            sig_buf = pld.alloc_window_buffer(64)
            for rank in pl.range(2):
                src = pld.window(src_buf, [32], dtype=pl.FP32)
                dst = pld.window(dst_buf, [32], dtype=pl.FP32)
                signal = pld.window(sig_buf, [1], dtype=pl.INT32)
                _dst, external_dst, _signal = self.chip(src, dst, external_dst, signal, worker=rank)

    result = ir.compile(P, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    code = (result.output_dir / "orchestration" / "host_orch.py").read_text()
    assert code.count('workspace_engines=("urma",)') == 1
    buffers = {
        name: domain
        for domain, name in re.findall(
            r'(__comm_d\d+)\.member\(\1_ranks\[[^\]]+\]\)\.buffers\["(\w+?)__ssa_v0"\]', code
        )
    }
    # A local-only slot joins the default domain alongside the MTE signal.
    assert buffers["dst_buf"] == buffers["sig_buf"]
    assert buffers["dst_buf"] != buffers["src_buf"]
    entry = next(line for line in code.splitlines() if line.startswith("_PYPTO_WINDOW_REQUIREMENTS = "))
    assert ast.literal_eval(entry.split(" = ", 1)[1])[0][2] is None


def test_make_session_requests_urma_workspace_without_a_transfer():
    program = _primitive_engine_program("get", "make_session", local_peer=False, same_domain=False)
    assert _lower(program).count('workspace_engines=("urma",)') == 1


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("local_scratch", [False, True])
@pytest.mark.parametrize("mixed_engines", [False, True])
def test_external_window_session_without_transfer(tmp_path, local_scratch, mixed_engines):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            src: pld.DistributedTensor[[1, 64], pl.FP32],
            window: pld.DistributedTensor[[1, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
        ) -> pl.Tensor[[1, 64], pl.FP32]:
            ctx = pld.get_comm_ctx(window)
            _session = pld.system.make_session(ctx)
            if mixed_engines:
                tile = pld.tile.remote_load(window, 1, [0, 0], [1, 64])
            else:
                tile = pl.load(src, [0, 0], [1, 64])
            return pl.store(tile, [0, 0], out)

        @pl.function(type=pl.FunctionType.Orchestration)
        def chip(
            self,
            src: pld.DistributedTensor[[1, 64], pl.FP32],
            window: pld.DistributedTensor[[1, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
        ) -> pl.Tensor[[1, 64], pl.FP32]:
            return self.kernel(src, window, out)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            window: pld.DistributedTensor[[1, 64], pl.FP32],
            other: pld.DistributedTensor[[1, 64], pl.FP32],
            out: pl.Out[pl.Tensor[[2, 1, 64], pl.FP32]],
        ):
            if local_scratch:
                buf = pld.alloc_window_buffer(256)
                src = pld.window(buf, [1, 64], dtype=pl.FP32)
            else:
                src = other
            for rank in pl.range(2):
                self.chip(src, window, out[rank], worker=rank)

    if mixed_engines:
        # The domain pass must reject this before codegen inspects the HOST entry.
        program = passes.simplify()(passes.convert_to_ssa()(Program))
        conflict = "Communication buffer 'window.*cannot combine URMA.*MTE"
        with pytest.raises(ValueError, match=conflict):
            passes.materialize_comm_domain_scopes()(program)
        with pytest.raises(ValueError, match=conflict):
            ir.compile(Program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True)
    else:
        result = ir.compile(
            Program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, skip_ptoas=True
        )
        host = (result.output_dir / "orchestration" / "host_orch.py").read_text()
        entry = next(line for line in host.splitlines() if line.startswith("_PYPTO_WINDOW_REQUIREMENTS = "))
        requirements = ast.literal_eval(entry.split(" = ", 1)[1])
        assert requirements[0] == (False, (0, 1), "urma")
        assert requirements[1][2] is None


@pytest.mark.parametrize("async_op", ["get", "put"])
def test_single_rank_domain_rejects_mixed_primitives(async_op):
    program = _primitive_engine_program(
        "get", async_op, local_peer=True, same_domain=True, rank_count=1, same_buffer=True
    )
    with pytest.raises(ValueError, match="cannot combine URMA.*MTE"):
        _lower(program)


@pytest.mark.parametrize("local_peer", [False, True])
def test_primitive_remote_engines_through_submit(local_peer):
    program = _primitive_engine_program(
        "get", "put", local_peer=local_peer, same_domain=True, submit=True, same_buffer=True
    )
    with pytest.raises(ValueError, match="cannot combine URMA.*MTE"):
        _lower(program)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("mte_op", ["get", "put", "remote_load", "remote_store"])
@pytest.mark.parametrize("local_peer", [False, True])
@pytest.mark.parametrize("same_buffer", [False, True])
def test_primitive_remote_engines_default_pipeline(tmp_path, mte_op, local_peer, same_buffer):
    # The normal pipeline lowers tensor put/get/store into tile operations
    # before checking domains. Exercise that path as well as the focused passes.
    program = _primitive_engine_program(
        mte_op, "get", local_peer=local_peer, same_domain=True, same_buffer=same_buffer
    )
    if same_buffer:
        with pytest.raises(ValueError, match="cannot combine URMA.*MTE"):
            ir.compile(program, output_dir=str(tmp_path), platform="a5", skip_ptoas=True)
    else:
        result = ir.compile(program, output_dir=str(tmp_path), platform="a5", skip_ptoas=True)
        code = (result.output_dir / "orchestration" / "host_orch.py").read_text()
        assert code.count("orch.get_or_allocate_domain(") == 2
        assert code.count('workspace_engines=("urma",)') == 1


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
def test_materialized_scope_splits_when_buffers_gain_distinct_engines(ascend_backend):
    before = _primitive_engine_program("get", "put", local_peer=False, same_domain=True, enable_engines=False)
    initial = passes.materialize_comm_domain_scopes()(before)
    host = initial.get_function("host")
    assert host is not None
    assert isinstance(host.body, ir.CommDomainScopeStmt)
    original_slots = list(host.body.slots)
    assert len(original_slots) == 2
    assert list(host.body.engines) == []

    # Replace the initially communication-free callable while keeping the
    # already materialized HOST buffers and views. The pass must split the
    # original scope, not replace the WindowBuffer identities its views hold.
    with_engines = _primitive_engine_program("get", "put", local_peer=False, same_domain=True)
    program = ir.Program(
        [host, *[f for f in with_engines.functions.values() if f.name != "host"]], "rerun", host.span
    )
    updated = passes.materialize_comm_domain_scopes()(program)
    updated_host = updated.get_function("host")
    assert updated_host is not None
    outer = updated_host.body
    assert isinstance(outer, ir.CommDomainScopeStmt)
    inner = outer.body
    assert isinstance(inner, ir.CommDomainScopeStmt)
    assert list(outer.engines) == ["urma"]
    # Only the MTE subgroup needs the A2/A3 Host peer mapping.
    needs_sdma = ascend_backend == BackendType.Ascend910
    assert list(inner.engines) == (["sdma"] if needs_sdma else [])
    assert outer.slots[0] is original_slots[0]
    assert inner.slots[0] is original_slots[1]
    ir.assert_structural_equal(updated, passes.materialize_comm_domain_scopes()(updated))
    code = _lower(updated)
    assert code.count('workspace_engines=("sdma",)') == int(needs_sdma)
    assert ("host._requires_sdma = True" in code) == needs_sdma
    assert code.count("orch.get_or_allocate_domain(") == 2
    assert code.count('workspace_engines=("urma",)') == 1


def _host_spmd_source(program, *, host_read=False):
    """Exercise the wrapper transformations before the distributed late passes."""
    program = passes.convert_to_ssa()(program)
    program = passes.flatten_call_expr()(program)
    program = passes.outline_cluster_scopes()(program)
    program = passes.derive_call_directions()(program)
    ir.assert_structural_equal(program, ir.deserialize(ir.serialize(program)))
    ir.assert_structural_equal(program, pl.parse(ir.python_print(program, format=False)))
    source = _lower(program)
    compile(source, "host_spmd.py", "exec")
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            assert node.col_offset == 0
    assert "make_tensor_arg" not in source and "pypto.runtime" not in source
    assert "ImportRegistry" not in source
    assert ("orch.host_view(" in source or "orch.get_tensor_data(" in source) == host_read
    return source


@pytest.mark.parametrize(
    ("dtype", "out_dtype"),
    [
        ("FP32", "FP32"),
        ("FP16", "FP16"),
        ("BF16", "BF16"),
        ("BF16", "FP32"),
        ("FP32", "FP16"),
        ("INT32", "INT8"),
    ],
)
def test_host_access_strided_assemble(host_orch_worker, dtype, out_dtype):
    """Use a HOST read to place only the valid rectangle in a strided output."""
    import torch  # noqa: PLC0415
    from simpler.task_interface import DataType  # noqa: PLC0415

    program = pl.parse(f"""@pl.program
class Program:
    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, src: pl.Tensor[[2, 3], pl.{dtype}], positions: pl.Tensor[[2], pl.INT32],
             out: pl.Out[pl.Tensor[[2, 4, 5], pl.{out_dtype}]]):
        start = pl.read(positions, [1])
        valid = pl.slice(src, [2, 3], [0, 0], valid_shape=[2, 2])
        out = pl.assemble(out, valid, [1, 1, start])
        return out
""")
    code = _lower(program, convert_to_ssa=True)
    assert "ImportRegistry" not in code and "frombuffer" not in code
    assert "torch.uint16" not in code
    if dtype == out_dtype:
        assert "import torch" not in code
    namespace = {}
    exec(code, namespace)
    dtypes = {
        "FP32": (torch.float32, DataType.FLOAT32),
        "FP16": (torch.float16, DataType.FLOAT16),
        "BF16": (torch.bfloat16, DataType.BFLOAT16),
        "INT32": (torch.int32, DataType.INT32),
        "INT8": (torch.int8, DataType.INT8),
    }
    torch_dtype, wire_dtype = dtypes[dtype]
    out_torch_dtype, out_wire_dtype = dtypes[out_dtype]
    src = torch.arange(12, dtype=torch_dtype).share_memory_()
    # The second valid element must wrap to -128 on INT8 assignment. A scalar
    # constructor would fail here after the first element was already written.
    src[3] = 128 if dtype == "INT32" else -3
    dst = torch.full((2, 4, 10), -1, dtype=out_torch_dtype).share_memory_()
    positions = host_orch_worker.create_buffer(8)
    tensors = {
        "src__ssa_v0": host_orch_worker.make_tensor_arg(src, (2, 6), wire_dtype)[:, 1::2],
        "out__ssa_v0": host_orch_worker.make_tensor_arg(dst, tuple(dst.shape), out_wire_dtype)[:, :, 1::2],
        "positions__ssa_v0": positions.tensor((2,), DataType.INT32),
    }

    def graph(orch, args, cfg):
        namespace["host"](orch, args, cfg, tensors=tensors, callables={}, sub_ids={}, _keep=[], world_size=1)

    entry = host_orch_worker.register(graph, kind="orch")
    for start in (0, 3):
        dst.fill_(-1)
        with positions.host_view() as data:
            data.cast("B").cast("i")[1] = start
        host_orch_worker.run(entry)
        expected = torch.full_like(dst, -1)
        expected[1, 1:3, 1 + 2 * start : 1 + 2 * (start + 2) : 2] = src.reshape(2, 6)[:, 1:5:2]
        assert torch.equal(dst, expected)
    host_orch_worker.release_buffer(positions)


@pytest.mark.parametrize("dtype", ["FP16", "BF16"])
def test_host_spmd_low_precision_reads(host_orch_worker, monkeypatch, dtype):
    """Ordinary scalar reads and the rank prefix must preserve signed bit patterns."""
    from unittest.mock import Mock  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from simpler import task_interface as interface  # noqa: PLC0415

    program = pl.parse(f"""@pl.program
class Program:
    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def chip(self, shared: pl.Scalar[pl.{dtype}], local: pl.Scalar[pl.{dtype}]):
        return

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, values: pl.Tensor[[3], pl.{dtype}]):
        shared = pl.read(values, [2])
        with pld.spmd([0, 1]):
            local = pl.read(values, [pld.rank_idx()])
            self.chip(shared, local)
""")
    code = _host_spmd_source(program, host_read=True)
    assert "torch.uint16" not in code
    assert "orch.get_tensor_data(" in code and "with orch.host_view(" in code
    namespace = {}
    plan = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(interface, "GroupTaskArgs", lambda: plan)
        exec(code, namespace)
    torch_dtype, wire_dtype = {
        "FP16": (torch.float16, interface.DataType.FLOAT16),
        "BF16": (torch.bfloat16, interface.DataType.BFLOAT16),
    }[dtype]
    # Use a Worker-owned buffer so the test also runs on Torch 2.2, without
    # relying on the storage APIs used by Simpler for shared Torch inputs.
    data = torch.tensor([0, -0.5, 0, 1.25, 0, -2], dtype=torch_dtype)
    buffer = host_orch_worker.create_buffer(data.numel() * data.element_size())
    with buffer.host_view() as raw:
        torch.frombuffer(raw, dtype=torch_dtype).copy_(data)
    wire = buffer.tensor((6,), wire_dtype)[1::2]

    def graph(orch, args, config):
        namespace["host"](
            Mock(wraps=orch, submit_next_level_group=Mock()),
            args,
            config,
            tensors={"values__ssa_v0": wire},
            callables={"chip": object()},
            sub_ids={},
            _keep=[],
            world_size=2,
        )

    entry = host_orch_worker.register(graph, kind="orch")
    host_orch_worker.run(entry)
    host_orch_worker.release_buffer(buffer)
    shared, local = plan.add_scalar.call_args_list
    assert shared.args == (-2.0,)
    assert local.args == ([-0.5, 1.25],)


def test_host_spmd_per_rank_scalars(monkeypatch, host_orch_worker):
    """Exercise actual Simpler expansion with strided metadata, aliases and non-affine arithmetic."""
    from unittest.mock import Mock  # noqa: PLC0415

    import torch  # noqa: PLC0415
    from simpler.callable_identity import CallableHandle  # noqa: PLC0415
    from simpler.orchestrator import Orchestrator  # noqa: PLC0415
    from simpler.task_interface import DataType  # noqa: PLC0415

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(
            self,
            n: pl.Scalar[pl.INT32],
            blocks: pl.Scalar[pl.INT32],
            peer: pl.Scalar[pl.INDEX],
            offset: pl.Scalar[pl.INDEX],
            common: pl.Scalar[pl.INT32],
            reverse: pl.Scalar[pl.INT32],
        ):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, counts: pl.Tensor[[3], pl.INT32], base: pl.Scalar[pl.INDEX]):
            with pld.spmd([2, 0, 3]):
                r = pld.rank_idx()
                n = pl.read(counts, [r])
                blocks = (n + 127) // 128
                common = pl.read(counts, [0])
                reverse = pl.read(counts, [2 - r])
                self.chip(n, blocks, (r + 1) % 3, base + 8 * r, common, reverse)

    source = _host_spmd_source(Program, host_read=True)
    assert source.count("orch.submit_next_level_group(") == 1
    assert source.count(" = GroupTaskArgs()") == 1
    assert source.count("with orch.host_view(") == 1
    assert "[:3].tolist()" in source
    assert "orch.get_tensor_data(" in source
    assert "torch" not in source
    monkeypatch.setitem(sys.modules, "pypto.runtime", None)
    namespace = {}
    exec(source, namespace)
    storage = torch.full((8,), -1, dtype=torch.int32).share_memory_()
    full = host_orch_worker.make_tensor_arg(storage, (8,), DataType.INT32)
    sink = Mock()
    submit = Orchestrator(sink).submit_next_level_group

    def graph(orch, args, config):
        # Only the CHIP submission is intercepted. Storage and permissions
        # belong to the live Worker running this callback.
        target = SimpleNamespace(
            host_view=orch.host_view,
            get_tensor_data=orch.get_tensor_data,
            submit_next_level_group=submit,
        )
        namespace["host"](
            target,
            args,
            config,
            tensors={"counts__ssa_v0": wire, "base__ssa_v0": base},
            callables={"chip": CallableHandle("sha256:" + "00" * 32, "CHIP_CALLABLE", "LOCAL_CHIP")},
            sub_ids={},
            _keep=[],
            world_size=4,
        )

    entry = host_orch_worker.register(graph, kind="orch")
    for values, base, view, wire in [
        ([64, 256, 129], 3, storage[1:7:2], full[1::2]),
        ([0, 8, 512], 5, storage[:3], full[:3]),
        ([32, 128, 7], 9, storage[:3], full[:3]),
    ]:
        view.copy_(torch.tensor(values))
        sink.reset_mock()
        host_orch_worker.run(entry)
        sink.submit_next_level_group.assert_called_once()
        _, _, _, members, _, targets, *_ = sink.submit_next_level_group.call_args.args
        assert targets == [2, 0, 3]
        assert [m.tensor_count() for m in members] == [0, 0, 0]
        assert [[m.scalar(i) for i in range(m.scalar_count())] for m in members] == [
            [v, (v + 127) // 128, (r + 1) % 3, base + 8 * r, values[0], values[2 - r]]
            for r, v in enumerate(values)
        ]


def test_host_spmd_scalar_arithmetic_and_symbolic_slice(monkeypatch):
    """One SSA expression can drive a view and a scalar with the same signed step."""
    from unittest.mock import MagicMock, Mock  # noqa: PLC0415

    interface = pytest.importorskip("simpler.task_interface")

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[8], pl.FP32], i: pl.Scalar[pl.INDEX], shared: pl.Scalar[pl.INDEX]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[8, 8], pl.FP32], start: pl.Scalar[pl.INDEX], step: pl.Scalar[pl.INDEX]):
            with pld.spmd([2, 0, 1]):
                r = pld.rank_idx()
                i = start - r * step
                shared = start + step
                self.chip(x[i], i, shared)

    source = _host_spmd_source(Program)
    assert any(
        isinstance(node, ast.FunctionDef) and node.name != "host" for node in ast.walk(ast.parse(source))
    )
    namespace = {}
    plan = Mock()
    with monkeypatch.context() as patch:
        patch.setattr(interface, "GroupTaskArgs", lambda: plan)
        exec(source, namespace)
    namespace["host"](
        MagicMock(),
        None,
        None,
        tensors={
            "x__ssa_v0": SimpleNamespace(shapes=(8, 8), strides=(16, 1)),
            "start__ssa_v0": 6,
            "step__ssa_v0": 2,
        },
        callables={"chip": object()},
        sub_ids={},
        _keep=[],
        world_size=3,
    )
    assert plan.add_tensor.call_args.kwargs["offset_bytes"] == 6 * 16 * 4
    assert plan.add_tensor.call_args.kwargs["rank_stride_bytes"] == -2 * 16 * 4
    indices, shared = plan.add_scalar.call_args_list
    assert tuple(indices.args[0]) == (6, 4, 2)
    assert shared.args == (8,)


def test_host_spmd_rejects_writable_control_input():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, n: pl.Scalar[pl.INT32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, counts: pl.InOut[pl.Tensor[[2], pl.INT32]]):
            with pld.spmd(2):
                n = pl.read(counts, [pld.rank_idx()])
                self.chip(n)

    with pytest.raises(ValueError, match="read-only entry tensor"):
        _host_spmd_source(Program)


def test_host_spmd_read_keeps_rank_dependency():
    """A data-dependent index cannot describe a strided view."""

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[8], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[2, 8], pl.FP32], counts: pl.Tensor[[2], pl.INT32]):
            with pld.spmd(2):
                r = pld.rank_idx()
                n = pl.read(counts, [r])
                self.chip(x[n])

    with pytest.raises(ValueError, match="affine rank offsets"):
        _host_spmd_source(Program)


def test_host_spmd_static_scalar_tuple_does_not_emit_a_rank_loop():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, offset: pl.Scalar[pl.INDEX]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            with pld.spmd([3, 1, 0]):
                r = pld.rank_idx()
                i = 2 - r
                self.chip(i * 128)

    source = _host_spmd_source(Program)
    assert not any(isinstance(node, (ast.For, ast.comprehension)) for node in ast.walk(ast.parse(source)))
    code = compile(source, "host_spmd.py", "exec")
    import types  # noqa: PLC0415

    host = next(c for c in code.co_consts if isinstance(c, types.CodeType) and c.co_name == "host")
    helper = next(c for c in host.co_consts if isinstance(c, types.CodeType))
    assert (256, 128, 0) in helper.co_consts


@pytest.mark.parametrize("dim_name", ["GroupTaskArgs", "_TENSOR_OUTPUT_EXISTING"])
def test_host_spmd_dense_rows_use_bound_strides_and_dynamic_extents(dim_name):
    width = pl.dynamic(dim_name)

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[width, 4], pl.FP32], out: pl.Out[pl.Tensor[[width, 4], pl.FP32]]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            x: pl.Tensor[[2, width, 4], pl.FP32],
            out: pl.Out[pl.Tensor[[2, width, 4], pl.FP32]],
        ):
            with pld.spmd([1, 0]):
                r = pld.rank_idx()
                self.chip(x[r], out[r])

    source = _host_spmd_source(Program)
    assert ".shapes[1]" in source
    if dim_name == "GroupTaskArgs":
        assert re.search(
            r"^from simpler\.task_interface import .*GroupTaskArgs as GroupTaskArgs_\b", source, re.M
        )
        assert " = GroupTaskArgs_()" in source
    else:
        assert "_TENSOR_OUTPUT_EXISTING_ = TensorArgType.OUTPUT_EXISTING" in source
        assert ", _TENSOR_OUTPUT_EXISTING_, name=" in source
    assert source.count(".add_tensor(") == 2
    assert source.count(".shapes[1:]") == 2
    assert source.count(".strides[1:]") == 2
    assert source.count(".strides[0] * 4") == 2
    assert "view_fields(" not in source
    assert source.count("orch.submit_next_level_group(") == 1


@pytest.mark.parametrize("container", [list, tuple])
def test_host_spmd_forwards_array_and_dense_row_pitch(monkeypatch, container):
    from unittest.mock import MagicMock, Mock  # noqa: PLC0415

    interface = pytest.importorskip("simpler.task_interface")
    width = pl.dynamic("GroupTaskArgs")

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[width], pl.BF16], w: pl.Tensor[[width], pl.BF16]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[2, width], pl.BF16], w: pl.Array[2, pl.Tensor[[width], pl.BF16]]):
            with pld.spmd([1, 0]):
                r = pld.rank_idx()
                self.chip(x[r], w[r])

    namespace = {}
    plan = Mock()
    source = _host_spmd_source(Program)
    with monkeypatch.context() as patch:
        patch.setattr(interface, "GroupTaskArgs", lambda: plan)
        exec(source, namespace)
    dense = SimpleNamespace(shapes=(2, 8), strides=(16, 1))
    weights = container(SimpleNamespace(shapes=(8,)) for _ in range(2))

    def invoke():
        namespace["host"](
            MagicMock(),
            None,
            None,
            tensors={"x__ssa_v0": dense, "w__ssa_v0": weights},
            callables={"chip": object()},
            sub_ids={},
            _keep=[],
            world_size=2,
        )

    invoke()
    row, array = plan.add_tensor.call_args_list
    assert len(row.args) == len(array.args) == 1  # Default INPUT for dense and array arguments.
    assert row.args[0] is dense
    assert row.kwargs["shape"] == (8,)
    assert row.kwargs["strides"] == (1,)
    assert row.kwargs["rank_stride_bytes"] == 32
    assert array.args[0] is weights
    assert array.kwargs == {"name": "w__ssa_v0"}
    dense.shapes = (1, 8)
    with pytest.raises(ValueError, match="requires 2 rows"):
        invoke()


def test_host_spmd_array_binding_through_if_and_loop():
    """Aliases, branch results and loop carries must all reference the same HOST dictionary."""

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[8], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            x: pl.Array[2, pl.Tensor[[8], pl.FP32]],
            y: pl.Array[2, pl.Tensor[[8], pl.FP32]],
            n: pl.Scalar[pl.INDEX],
        ):
            selected = x
            if n > 0:
                selected = y
            for i in pl.range(1, n):
                selected = x
            with pld.spmd(2):
                self.chip(selected[pld.rank_idx()])

    source = _host_spmd_source(Program)
    # Bare names would read unbound locals before the group sees its descriptor tuple.
    assert not any(
        isinstance(node, ast.Name) and node.id.startswith("selected__")
        for node in ast.walk(ast.parse(source))
    )
    assert 'tensors["selected__phi_' in source
    assert 'tensors["selected__iter_' in source


def test_host_spmd_mixed_dispatch_uses_signature_for_binding():
    """Only the entry's requirement for the group API depends on its body."""

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[8], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            other: pl.Tensor[[2, 8], pl.FP32],
            x: pl.Tensor[[2, 8], pl.FP32],
            w: pl.Array[2, pl.Tensor[[8], pl.FP32]],
        ):
            self.chip(other[0], worker=0)
            alias = x
            with pld.spmd(2) as first:
                self.chip(alias[pld.rank_idx()])
            with pld.spmd(2, deps=[first]):
                self.chip(w[pld.rank_idx()])

    source = _host_spmd_source(Program)
    assert "host._requires_group_task_args = True" in source
    assert "_spmd_tensor_params" not in source
    assert "orch.submit_next_level(" in source
    assert source.count("orch.submit_next_level_group(") == 2
    # Both regular and group submissions default to INPUT, even with keyword arguments.
    assert "TensorArgType" not in source
    calls = [
        node
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "add_tensor"
    ]
    assert [len(call.args) for call in calls] == [1, 1, 1]


def test_host_spmd_six_dimensional_source_passes_five_dimensional_view():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[3, 2, 4, 1, 8], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pl.Tensor[[2, 3, 2, 4, 1, 8], pl.FP32]):
            with pld.spmd(2):
                self.chip(x[pld.rank_idx()])

    source = _host_spmd_source(Program)
    assert source.count(".add_tensor(") == 1
    assert "shape=_ta_0_t0.shapes[1:], strides=_ta_0_t0.strides[1:]" in source
    assert "rank_stride_bytes=_ta_0_t0.strides[0] * 4" in source
    assert "view_fields(" not in source


def test_host_spmd_reversed_bool_rows_use_storage_width():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, mask: pl.Tensor[[8], pl.BOOL]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, mask: pl.Tensor[[2, 8], pl.BOOL]):
            with pld.spmd(2):
                r = pld.rank_idx()
                self.chip(mask[1 - r])

    source = _host_spmd_source(Program)
    # Simpler's affine offset calculation expects bits per storage element.
    assert 'view_fields(_ta_0_t0, _ta_0_workers, "mask__ssa_v0", 8,' in source
    assert "((1, 8), (1, 0), (-1, 0), (0,))" in source


def test_host_spmd_window_uses_group_member_order():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pld.DistributedTensor[[64], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            storage = pld.alloc_window_buffer(256)
            with pld.spmd([1, 0]):
                x = pld.window(storage, [64], dtype=pl.FP32)
                self.chip(x)

    program = passes.convert_to_ssa()(Program)
    program = passes.flatten_call_expr()(program)
    program = passes.outline_cluster_scopes()(program)
    program = passes.derive_call_directions()(program)
    source, _ = _lower_host_collectives(program)
    compile(source, "host_spmd.py", "exec")
    assert "_workers = [1, 0]" in source
    assert "window_members(__comm_d0, _ta_0_workers," in source
    assert source.count(".add_tensor(") == 1
    assert source.count(".add_domain_context(__comm_d0)") == 1
    assert source.count("orch.submit_next_level_group(") == 1


def test_host_spmd_rejects_ungranted_window_before_group_submit():
    from unittest.mock import Mock  # noqa: PLC0415

    interface = pytest.importorskip("simpler.task_interface")
    from simpler.buffer import wrap_device_malloc  # noqa: PLC0415

    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pld.DistributedTensor[[64], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, x: pld.DistributedTensor[[64], pl.FP32]):
            with pld.spmd([0, 1]):
                self.chip(x)

    # The topology lists both ranks, but only worker 0 is mapped on this L3.
    ref = interface.CommDomainRef(b"external", 3, 1)
    buffers = {"payload": wrap_device_malloc(0x1000, 256, b"external", 1)}
    domain = interface.CommDomainHandle(
        name="borrowed",
        ref=ref,
        buffers=(interface.GlobalDomainBuffer("payload", 256, dtype="opaque", count=256),),
        members=(interface.CommDomainMember(0, 0, 0, 0, buffers), interface.CommDomainMember(1, 1, 1, 1)),
        contexts={0: interface.ChipDomainContext("borrowed", 0, 2, 100, 0, 256, buffers)},
        _release_fn=None,
    )
    args = interface.TaskArgs()
    for value in (0, *encode_domain_ref(ref)):
        args.add_scalar(value)
    orch = Mock()
    orch.get_domain.return_value = domain
    namespace = {}
    exec(_host_spmd_source(Program), namespace)
    with pytest.raises(KeyError) as error:
        namespace["host"](
            orch, args, None, tensors={}, callables={"chip": object()}, sub_ids={}, _keep=[], world_size=2
        )
    assert error.value.args == (1,)
    orch.get_domain.assert_called_once_with(ref)
    orch.submit_next_level_group.assert_not_called()


def test_host_spmd_builds_one_template_in_logical_rank_order():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(
            self,
            x: pl.Tensor[[8], pl.FP32],
            w: pl.Tensor[[8], pl.FP32],
            y: pl.Out[pl.Tensor[[8], pl.FP32]],
            r: pl.Scalar[pl.INDEX],
        ):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            x: pl.Tensor[[4, 8], pl.FP32],
            w: pl.Array[4, pl.Tensor[[8], pl.FP32]],
            y: pl.Out[pl.Array[4, pl.Tensor[[8], pl.FP32]]],
        ):
            with pld.spmd([2, 0, 6, 4]):
                r = pld.rank_idx()
                alias = w[r]
                self.chip(x[3 - r], alias, y[r], r)

    source = _host_spmd_source(Program)
    assert source.count(" = GroupTaskArgs()") == 1
    assert source.count("orch.submit_next_level_group(") == 1
    assert source.count(".add_tensor(") == 3
    assert source.count(".add_scalar((0, 1, 2, 3))") == 1
    assert "_workers = [2, 0, 6, 4]" in source
    assert ", _TENSOR_OUTPUT_EXISTING," in source
    assert "((1, 8), (3, 0), (-1, 0), (0,))" in source
    assert not any(isinstance(node, (ast.For, ast.comprehension)) for node in ast.walk(ast.parse(source)))


@pytest.mark.parametrize("workers", [[3], [3, 1], [2, 0, 6, 4]])
def test_host_spmd_rank_scalar_expands_in_submission_order(workers):
    from unittest.mock import Mock  # noqa: PLC0415

    pytest.importorskip("simpler.task_interface")
    from simpler.callable_identity import CallableHandle  # noqa: PLC0415
    from simpler.orchestrator import Orchestrator  # noqa: PLC0415

    program = pl.parse(f"""@pl.program
class Program:
    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def chip(self, n: pl.Scalar[pl.INDEX], rank: pl.Scalar[pl.INDEX]):
        return

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, n: pl.Scalar[pl.INDEX]):
        with pld.spmd({workers}):
            self.chip(n, pld.rank_idx())
""")
    namespace = {}
    exec(_host_spmd_source(program), namespace)
    sink = Mock()
    chip = CallableHandle("sha256:" + "00" * 32, "CHIP_CALLABLE", "LOCAL_CHIP")
    namespace["host"](
        Orchestrator(sink),
        None,
        None,
        tensors={"n__ssa_v0": 17},
        callables={"chip": chip},
        sub_ids={},
        _keep=[],
        world_size=8,
    )
    sink.submit_next_level_group.assert_called_once()
    _, _, _, members, _, targets, *_ = sink.submit_next_level_group.call_args.args
    assert targets == workers
    assert [m.scalar_count() for m in members] == [2] * len(workers)
    assert [(m.scalar(0), m.scalar(1)) for m in members] == [(17, r) for r in range(len(workers))]


def test_host_spmd_leaves_calendar_selection_to_chip():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, rank: pl.Scalar[pl.INDEX]):
            pl.system.set_outer_calendar_hash(rank + 1)

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self):
            with pld.spmd([1, 0]):
                self.chip(pld.rank_idx())

    source = _host_spmd_source(Program)
    assert source.count("orch.submit_next_level_group(") == 1
    assert source.count(".add_scalar(") == 1
    assert "outer_calendar_hash" not in source


def test_host_spmd_submit_dep_and_output_chain():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def write(self, out: pl.Out[pl.Tensor[[8], pl.FP32]]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, out: pl.Out[pl.Array[2, pl.Tensor[[8], pl.FP32]]]):
            with pld.spmd(2) as first:
                r = pld.rank_idx()
                self.write(out[r])
            with pld.spmd([1, 0], deps=[first]):
                r = pld.rank_idx()
                self.write(out[r])

    source = _host_spmd_source(Program)
    assert source.count("orch.submit_next_level_group(") == 2
    assert "_workers = [0, 1]" in source and "_workers = [1, 0]" in source
    assert "first__ssa_v0 = _ta_0_handle" in source
    assert "_ta_1.add_dep_wait(first__ssa_v0)" in source
    assert "_ta_0_t0, _TENSOR_OUTPUT_EXISTING" in source
    assert "_ta_1_t0, _TENSOR_INOUT" in source
    assert source.count("TensorArgType.") == 2
    assert "_TENSOR_OUTPUT_EXISTING = TensorArgType.OUTPUT_EXISTING" in source
    assert "_TENSOR_INOUT = TensorArgType.INOUT" in source
    assert 'orch.submit_next_level_group(callables["write"], _ta_0,' in source
    assert 'orch.submit_next_level_group(callables["write$inout$0"], _ta_1,' in source


def _host_overwrite_source(program):
    """Check the HOST dispatch and its CHIP signature table from the same lowering."""
    program = passes.flatten_call_expr()(passes.convert_to_ssa()(program))
    outlined = passes.outline_cluster_scopes()(program)
    cg = codegen.DistributedCodegen()
    source = cg.generate(passes.derive_call_directions()(outlined))
    compile(source, "host_orch.py", "exec")
    return source, cg.get_chip_inout_variants()


def test_host_single_chip_overwrites_select_matching_signature():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def write(
            self, x: pl.Tensor[[8], pl.FP32], rank: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[8], pl.FP32]]
        ):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            x: pl.Tensor[[8], pl.FP32],
            dst: pl.Out[pl.Array[2, pl.Tensor[[8], pl.FP32]]],
            scratch: pl.Out[pl.Array[2, pl.Tensor[[8], pl.FP32]]],
        ):
            self.write(x, 0, dst[0], worker=0)
            self.write(x, 1, dst[0], worker=1)
            for r in pl.range(2):
                self.write(x, r, scratch[0], worker=r)

    source, variants = _host_overwrite_source(Program)
    # The scalar occupies no tensor slot. The loop must order writes across
    # iterations even though scratch has no writer before the loop.
    assert variants == {"write$inout$1": [1]}
    assert re.findall(r"\.add_tensor\(.+?, _TENSOR_(\w+)\)", source) == [
        "OUTPUT_EXISTING",
        "INOUT",
        "INOUT",
    ]
    assert 'orch.submit_next_level(callables["write"], _ta_0, config, worker=0)' in source
    assert 'orch.submit_next_level(callables["write$inout$1"], _ta_1, config, worker=1)' in source
    assert 'orch.submit_next_level(callables["write$inout$1"], _ta_2,' in source


def test_pod_host_overwrites_keep_python_callable():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def node(self, out: pl.Out[pl.Tensor[[8], pl.FP32]]):
            return out

        @pl.function(level=pl.Level.POD, role=pl.Role.Orchestrator)
        def pod(self, dst: pl.Out[pl.Tensor[[8], pl.FP32]]):
            updated = self.node(dst, worker=0)
            self.node(updated, worker=1)

    source, variants = _host_overwrite_source(Program)
    assert not variants
    assert re.findall(r"\.add_tensor\(.+?, _TENSOR_(\w+)\)", source) == ["OUTPUT_EXISTING", "INOUT"]
    assert source.count('orch.submit_next_level(callables["node"],') == 2


def test_host_subworker_overwrites_order_writes_without_chip_variants():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.HOST, role=pl.Role.SubWorker)
        def write(out: pl.Out[pl.Tensor[[8], pl.FP32]]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, dst: pl.Out[pl.Array[2, pl.Tensor[[8], pl.FP32]]]):
            self.write(dst[0])
            self.write(dst[0])

    source, variants = _host_overwrite_source(Program)
    # SubWorkers can run concurrently. The second tag must find the first
    # writer in TensorMap while both calls reuse the same Python callback.
    assert not variants
    assert re.findall(r"\.add_tensor\(.+?, _TENSOR_(\w+)\)", source) == ["OUTPUT_EXISTING", "INOUT"]
    assert 'orch.submit_sub(sub_ids["write"], _ta_0)' in source
    assert 'orch.submit_sub(sub_ids["write"], _ta_1)' in source


def test_host_spmd_output_variants_preserve_implicit_dependencies():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.HOST, role=pl.Role.SubWorker)
        def seed(out: pl.Out[pl.Tensor[[8], pl.FP32]]):
            return

        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def write(
            self,
            a: pl.Out[pl.Tensor[[8], pl.FP32]],
            rank: pl.Scalar[pl.INDEX],
            x: pl.Tensor[[8], pl.FP32],
            b: pl.Out[pl.Tensor[[8], pl.FP32]],
        ):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            a: pl.Out[pl.Array[2, pl.Tensor[[8], pl.FP32]]],
            x: pl.Tensor[[8], pl.FP32],
            b: pl.Out[pl.Array[2, pl.Tensor[[8], pl.FP32]]],
        ):
            self.seed(a[0])
            with pld.spmd(2) as _first:
                r = pld.rank_idx()
                self.write(a[r], r, x, b[r])
            with pld.spmd(2) as _second:
                r = pld.rank_idx()
                self.write(a[r], r, x, b[r])
            with pld.spmd([1, 0]) as _third:
                r = pld.rank_idx()
                self.write(a[r], r, x, b[r])
            self.write(a[0], 0, x, b[0], worker=0)

    source, variants = _host_overwrite_source(Program)
    # The SUB writes only a. Later groups overwrite both outputs. Worker 0
    # must also wait for worker 1's writes to row 0 in the reversed group.
    assert variants == {"write$inout$0": [0], "write$inout$0$2": [0, 2]}
    assert source.count('callables["write$inout$0"]') == 1
    assert source.count('callables["write$inout$0$2"]') == 3
    assert 'orch.submit_next_level(callables["write$inout$0$2"],' in source
    assert "TaskCompletion" not in source and ".wait(" not in source
    assert "add_dep_wait(" not in source


def test_host_no_dep_preserves_single_and_group_tensor_directions():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[8], pl.FP32], out: pl.Out[pl.Tensor[[8], pl.FP32]]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(
            self,
            x: pl.Tensor[[8], pl.FP32],
            dst: pl.Out[pl.Tensor[[8], pl.FP32]],
            shards: pl.Out[pl.Tensor[[2, 8], pl.FP32]],
        ):
            self.chip(pl.no_dep(x), pl.no_dep(dst), worker=0)
            with pld.spmd(2):
                r = pld.rank_idx()
                shard = pl.slice(shards, [1, 8], [r, 0], drop_dims=[0])
                self.chip(pl.no_dep(x), pl.no_dep(shard))

    source = _host_spmd_source(Program)
    # INPUT uses the default positional tag for TaskArgs and GroupTaskArgs.
    assert source.count("no_dep=True") == 4
    assert source.count("_TENSOR_OUTPUT_EXISTING, no_dep=True") == 2
    assert "TensorArgType.NO_DEP" not in source
    assert source.count("with orch.scope():") == 2
    assert "$inout$" not in source


@pytest.mark.parametrize(
    ("view", "error"),
    [
        ("x[(r + 1) % 2]", "affine"),
        ("x[r * r]", "affine"),
        ("w[1 - r]", "logical rank"),
        ("short[r]", "extent"),
    ],
)
def test_host_spmd_rejects_unrepresentable_template(view, error):
    program = pl.parse(f"""@pl.program
class Program:
    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def chip(self, x: pl.Tensor[[8], pl.FP32]):
        return

    @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
    def host(self, x: pl.Tensor[[2, 8], pl.FP32], w: pl.Array[2, pl.Tensor[[8], pl.FP32]],
             short: pl.Array[1, pl.Tensor[[8], pl.FP32]]):
        with pld.spmd(2):
            r = pld.rank_idx()
            self.chip({view})
""")
    with pytest.raises(ValueError, match=error):
        _host_spmd_source(program)


def test_host_spmd_cannot_write_through_read_only_capture():
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, out: pl.Out[pl.Tensor[[8], pl.FP32]]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, weights: pl.Array[2, pl.Tensor[[8], pl.FP32]]):
            with pld.spmd(2):
                r = pld.rank_idx()
                self.chip(weights[r])

    with pytest.raises(ValueError, match="Cannot write input tensor array"):
        _host_spmd_source(Program)


@pytest.fixture
def dynamic_array_host() -> str:
    @pl.program
    class Program:
        @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
        def chip(self, x: pl.Tensor[[8], pl.FP32]):
            return

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host(self, weights: pl.Array[2, pl.Tensor[[8], pl.FP32]]):
            for i in pl.range(2):
                self.chip(weights[(i + 1) % 2], worker=i)

    return _host_spmd_source(Program)


def test_host_spmd_dynamic_array_index_without_group(dynamic_array_host):
    source = dynamic_array_host
    assert "from simpler.group import array_element" in source
    assert "array_element(tensors[" in source and "% 2" in source
    assert "GroupTaskArgs" not in source
    assert "orch.submit_next_level(" in source


def test_host_dynamic_array_dispatches_selected_views(dynamic_array_host):
    from unittest.mock import Mock  # noqa: PLC0415

    buffer = pytest.importorskip("simpler.buffer")
    from simpler.task_interface import DataType  # noqa: PLC0415

    orch = Mock()
    namespace = {}
    exec(dynamic_array_host, namespace)
    # Distinguish two views of the same backing by the offsets sent to each worker.
    backing = buffer.create_host_shared_buffer(64, buffer.mint_owner_instance_id(), 1)
    try:
        weights = [backing.tensor((8,), DataType.FLOAT32, byte_offset=offset) for offset in (0, 32)]
        namespace["host"](
            orch,
            None,
            None,
            tensors={"weights__ssa_v0": weights},
            callables={"chip": object()},
            sub_ids={},
            _keep=[],
            world_size=2,
        )
        calls = orch.submit_next_level.call_args_list
        assert [(c.kwargs["worker"], c.args[1].tensor(0).byte_offset) for c in calls] == [(0, 32), (1, 0)]
    finally:
        backing.close()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
