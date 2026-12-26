# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Orchestration codegen for ``FunctionType.Graph``.

A Graph function is emitted once as a **named file-scope function**, and each
call site launches it with ``rt_submit_graph``. Named rather than an inlined
lambda because the runtime identifies a graph by a bare function pointer: a
lambda would mint one pointer per syntactic occurrence and burn through the
16-entry Definition cache.

The assertions that matter most are the ones covering silent failures. A
boundary scalar converted to an integer loses the parameter origin the runtime
uses to track it, and the value is frozen at its first-call number on every
later replay. Preserve the runtime's InheritableScalar wrapper instead.

Runtime-header integration checks also cover builtin orchestration templates.
"""

import re
import shutil
import subprocess
import tempfile
from contextlib import nullcontext
from pathlib import Path
from unittest import mock

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from _orchestration_codegen_common import (
    _assert_orchestration_compiles,
    _generate_orch_code,
    _out_of_scope_tensor_refs,
    _runtime_include_args,
)
from pypto import backend, ir
from pypto.backend import BackendType, pto_backend
from pypto.backend.driver import PartialCodegenError
from pypto.ir.compile import compile as ir_compile
from pypto.ir.compiled_program import CompiledProgram
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.ir.printer import python_print
from pypto.language.parser.diagnostics import InvalidOperationError, ParserTypeError
from pypto.pypto_core import codegen, passes
from pypto.runtime import RunConfig

# ``kernel_config.py`` is only written when ptoas is not skipped, but these tests
# are about the emitted orchestration and manifest, not kernel compilation. Stub
# the ptoas invocation as the neighbouring codegen tests do.
_STUB_PTOAS_OUTPUT = """\
#include "pto/pto-inst.hpp"
using namespace pto;

__global__ AICORE void stub_kernel(__gm__ float* v1) {}
"""


@pl.program
class Decoder:
    """One recordable layer, launched four times from the entry."""

    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[512, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        layer_idx: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        base = layer_idx * 128
        with pl.at(level=pl.Level.CORE_GROUP):
            t: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [base, 0], [128, 128])
            pl.store(t, [0, 0], c)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[512, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        for i in pl.range(4):
            c = self.layer(a, c, i)
        return c


@pytest.fixture(scope="module")
def artifact_root() -> Path:
    """Compile Decoder for host_build_graph and return the output directory."""
    out_dir = tempfile.mkdtemp()
    with (
        mock.patch(
            "pypto.backend.pto_backend._compile_pto_module",
            lambda _code, _name, _dir, _planner=None, **_kwargs: _STUB_PTOAS_OUTPUT,
        ),
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
    ):
        ir_compile(
            Decoder,
            skip_ptoas=False,
            platform="a2a3",
            output_dir=out_dir,
            dump_passes=False,
        )
    return Path(out_dir)


@pytest.fixture(scope="module")
def artifacts(artifact_root) -> dict[str, str]:
    """The emitted files, keyed by path relative to the output directory."""
    return {
        str(path.relative_to(artifact_root)): path.read_text()
        for path in artifact_root.rglob("*")
        if path.is_file() and path.suffix in {".cpp", ".py"}
    }


@pytest.fixture(scope="module")
def orch(artifacts) -> str:
    return artifacts["orchestration/main.cpp"]


def _graph_body(orch: str) -> str:
    """The emitted graph function, up to the entry that follows it."""
    start = orch.index("static void pypto_graph_layer")
    return orch[start : orch.index("aicpu_orchestration_entry")]


def _entry_body(orch: str) -> str:
    return orch[orch.index("aicpu_orchestration_entry") :]


# ---------------------------------------------------------------------------
# The emitted graph function
# ---------------------------------------------------------------------------


def test_graph_is_a_named_file_scope_function(orch):
    assert "static void pypto_graph_layer(const GraphTaskArgs& args) {" in orch


def test_boundary_tensors_are_bound_from_the_task_args(orch):
    body = _graph_body(orch)
    assert "const Tensor& a = args.tensor(0).ref();" in body
    assert "const Tensor& c = args.tensor(1).ref();" in body


def test_boundary_scalars_preserve_the_runtime_parameter(orch):
    """Forward InheritableScalar without converting it to the first call's value."""
    body = _graph_body(orch)
    assert "const auto layer_idx = args.scalar(0);" in body
    assert "const auto base = args.scalar(1);" in body


def test_graph_body_allocates_nothing(orch):
    # A bare alloc_tensors inside the region poisons the recording outright.
    assert "alloc_tensors(" not in _graph_body(orch)


def test_graph_body_task_vars_do_not_collide_with_the_entry(orch):
    # The graph body is emitted by a second codegen instance whose counters
    # restart at 0; without a prefix both would declare `params_t0`.
    assert "g0_params_t0" in _graph_body(orch)
    # Anchored: `"params_t0" in entry` is also true of `g0_params_t0`, so a
    # substring check passes even if the entry gained a prefix too — which is
    # the regression this guards against.
    entry = _entry_body(orch)
    assert re.search(r"(?<![0-9A-Za-z_])params_t0\b", entry), entry


# ---------------------------------------------------------------------------
# The call site
# ---------------------------------------------------------------------------


def test_call_site_submits_the_graph_by_key_and_pointer(orch):
    assert "rt_submit_graph(&pypto_graph_layer," in _entry_body(orch)


def test_derived_scalar_is_computed_at_the_call_site(orch):
    """LegalizeGraphBoundary moved ``base = layer_idx * 128`` out here.

    Inside the region it would have had no argument slot; out here it is an
    ordinary pass-through scalar the runtime can patch on replay.
    """
    entry = _entry_body(orch)
    assert "(i * 128)" in entry
    assert entry.count("add_scalar") == 2  # layer_idx and the hoisted base


def test_unused_graph_completion_is_not_captured(orch):
    # Plain calls without dependency consumers need no completion handle.
    entry = _entry_body(orch)
    assert "= rt_submit_graph" not in entry


# ---------------------------------------------------------------------------
# The manifest
# ---------------------------------------------------------------------------


def test_graph_is_not_a_kernel(artifacts):
    """A Graph has no .cpp under kernels/, so it must not reach KERNELS.

    Registering it would put an entry in the manifest pointing at a file that
    does not exist, which fails at runtime rather than at build time.
    """
    config = artifacts["kernel_config.py"]
    assert "pypto_graph_layer" not in config
    assert '"name": "layer"' not in config
    # The real kernel outlined out of the graph body is still listed.
    assert "layer_incore_0" in config


def test_artifact_targets_the_graph_runtime(artifacts):
    assert '"runtime": "host_build_graph"' in artifacts["kernel_config.py"]


# ---------------------------------------------------------------------------
# The generated file against the real runtime headers
# ---------------------------------------------------------------------------


def test_generated_orchestration_compiles_against_the_pinned_runtime(artifact_root):
    """Type-check the emitted file — the only check that covers the graph ABI.

    Every other test here matches generated *text*, so it agrees with whatever
    codegen currently emits. That cannot catch a mismatch with the runtime's
    actual types: `rt_submit_graph` takes `void (*)(const GraphTaskArgs&)` and
    `GraphTaskArgs` is a different `Arg` instantiation from `CoreTaskArgs`, while
    `args.tensor(i).ref()` yields `const simpler::hbg::Tensor&` (aliased
    `Tensor`). Emitting `CoreTaskArgs` or a boundary tensor type there is a
    hard compile error in the generated file that a string assertion happily
    confirms instead of catching.
    """
    _assert_orchestration_compiles(artifact_root / "orchestration" / "main.cpp")


def test_graph_deferred_waiter_marks_only_its_recorded_launch(tmp_path, ascend_backend):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, signal: pld.DistributedTensor[[1, 1], pl.INT32], out: pl.Tensor[[1, 1], pl.INT32]):
            with pl.manual_scope():
                with pl.graph("layer"):
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="waiter") as wait_tid:
                        pld.system.defer_wait(signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)
                    with pl.at(level=pl.Level.CORE_GROUP, name_hint="consumer", deps=[wait_tid]):
                        pl.write(out, [0, 0], pl.read(signal, [0, 0]))

    runtime = passes.RuntimeKind.HOST_BUILD_GRAPH
    with passes.PassContext([], runtime=runtime):
        program = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)
    # compile() also leaves its lowering context before invoking the backend.
    files = pto_backend.generate(program, str(tmp_path), skip_ptoas=True, runtime=runtime)
    source = files["orchestration/main.cpp"]
    cpp = tmp_path / "main.cpp"
    cpp.write_text(source)
    body = _graph_body(source)
    assert source.count("set_may_defer") == 1
    # A plain read of the same distributed signal has no peer wait. Only the
    # waiter gets an anchor, on its recorded CoreTaskArgs inside the Graph.
    assert source.count("set_phase_anchor") == 1
    assert (
        body.index("// Task 0: waiter")
        < body.index("g0_params_t0.launch_spec.set_may_defer(true);")
        < body.index("g0_params_t0.launch_spec.set_phase_anchor(true);")
        < body.index("rt_submit_aiv_task(0, g0_params_t0)")
        < body.index("// Task 1: consumer")
    )
    assert "rt_submit_graph(&pypto_graph_layer" in _entry_body(source)
    _assert_orchestration_compiles(cpp)


def test_graph_rejects_defer_wait_outside_a_kernel(ascend_backend):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, signal: pld.DistributedTensor[[1, 1], pl.INT32]):
            with pl.graph("layer"):
                pld.system.defer_wait(signal, offsets=[0, 0], expected=1, cmp=pld.WaitCmp.Ge)

    with (
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
        pytest.raises(ValueError, match="bypasses the deferred-waiter task contract"),
    ):
        PassManager.get_strategy(OptimizationStrategy.Default).run_passes(Program)


@pytest.mark.parametrize(
    "runtime", [passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, passes.RuntimeKind.HOST_BUILD_GRAPH]
)
@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
def test_collective_builtins_compile_against_runtime(tmp_path, runtime, ascend_backend):
    """Compile actual builtin specs, including their runtime-specific launch API."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Orchestration)
        def chip_orch(
            self,
            inp: pld.DistributedTensor[[8, 64], pl.FP32],
            data: pld.DistributedTensor[[8, 64], pl.FP32],
            signal: pld.DistributedTensor[[4, 8], pl.INT32],
            counts: pld.DistributedTensor[[4, 1], pl.INT32],
            recv: pld.DistributedTensor[[4, 1], pl.INT32],
        ):
            return data

        @pl.function(level=pl.Level.HOST, role=pl.Role.Orchestrator)
        def host_orch(self):
            input_buf = pld.alloc_window_buffer(8 * 64 * pl.FP32.get_byte())
            data_buf = pld.alloc_window_buffer(8 * 64 * pl.FP32.get_byte())
            signal_buf = pld.alloc_window_buffer(4 * 8 * pl.INT32.get_byte())
            counts_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            recv_buf = pld.alloc_window_buffer(4 * pl.INT32.get_byte())
            inp = pld.window(input_buf, [8, 64], dtype=pl.FP32)
            data = pld.window(data_buf, [8, 64], dtype=pl.FP32)
            signal = pld.window(signal_buf, [4, 8], dtype=pl.INT32)
            counts = pld.window(counts_buf, [4, 1], dtype=pl.INT32)
            recv = pld.window(recv_buf, [4, 1], dtype=pl.INT32)
            for r in pl.range(pld.world_size()):
                self.chip_orch(inp, data, signal, counts, recv, device=r)
            pld.tensor.all_to_all_v(inp, data, signal, counts, recv, core_num=4)
            pld.tensor.allreduce(data, signal, op=pld.ReduceOp.Sum, core_num=4)
            return 0

    with passes.PassContext([], runtime=runtime):
        context = passes.PassContext.current()
        program = passes.materialize_comm_domain_scopes()(Prog)
        program = passes.lower_host_tensor_collectives()(program)
        program = passes.materialize_dist_tensor_ctx()(program)
        program = passes.derive_call_directions()(program)
        program = passes.classify_iter_arg_carry()(passes.materialize_runtime_scopes()(program))
        # Lowering and builtin codegen must target the same runtime ABI.
        files = pto_backend.generate(program, str(tmp_path), skip_ptoas=True, runtime=runtime)
        assert passes.PassContext.current() is context
    arch = "a5" if ascend_backend == BackendType.Ascend950 else "a2a3"
    for variant in ("all_to_all_v__fp32", "allreduce__sum__fp32"):
        entry_cpp = tmp_path / f"{variant}.cpp"
        entry_cpp.write_text(
            files[f"next_levels/builtin.tensor.{variant}/orchestration/builtin_tensor_{variant}.cpp"]
        )
        _assert_orchestration_compiles(
            entry_cpp, runtime_name=passes.runtime_kind_to_name(runtime), arch=arch
        )


@pl.program
class _DynDim:
    """A Graph whose body reads a dynamic extent of a boundary tensor.

    `LegalizeGraphBoundary` only forbids a *launch* under a non-constant bound,
    so a dynamic loop that launches nothing is legal here.
    """

    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[pl.dynamic("N"), 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        n = pl.tensor.dim(a, 0)
        for _ in pl.range(n):
            pass
        with pl.at(level=pl.Level.CORE_GROUP):
            t: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [0, 0], [128, 128])
            pl.store(t, [0, 0], c)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[pl.dynamic("N"), 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        c = self.layer(a, c)
        return c


@pl.program
class _SubmitDeps:
    """A Graph whose body submits two tasks with an explicit TaskId edge."""

    @pl.function(type=pl.FunctionType.AIV)
    def k1(
        self, x: pl.Tensor[[128, 128], pl.FP32], o: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        t: pl.Tile[[128, 128], pl.FP32] = pl.load(x, [0, 0], [128, 128])
        o = pl.store(t, [0, 0], o)
        return o

    @pl.function(type=pl.FunctionType.AIV)
    def k2(
        self, x: pl.Tensor[[128, 128], pl.FP32], o: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        t: pl.Tile[[128, 128], pl.FP32] = pl.load(x, [0, 0], [128, 128])
        o = pl.store(t, [0, 0], o)
        return o

    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        d: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ):
        with pl.manual_scope():
            c, t1 = pl.spmd_submit(self.k1, a, c, core_num=1)
            d, _ = pl.spmd_submit(self.k2, c, d, core_num=1, deps=[t1])
        return c, d

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        d: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ):
        c, d = self.layer(a, c, d)
        return c, d


@pl.program
class _BatchedAllocs:
    """A Graph whose body allocates 20 tensors, each consumed by a launch.

    The interleaving is the point: a launch between two creates does not close
    the batch, so codegen packs all 20 into ``ceil(20 / 16) = 2``
    ``alloc_tensors`` calls -- two recorded nodes, not twenty.

    Under a constant-trip loop so the allocations stay in the region: Step C of
    ``LegalizeGraphBoundary`` hoists a *top-level* region allocation out to the
    call site, which is what ``_RegionAllocs`` below covers. The loop body is
    still one statement list, which is what the batching rule is about.
    """

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self, x: pl.Tensor[[128, 128], pl.FP32], o: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        t: pl.Tile[[128, 128], pl.FP32] = pl.load(x, [0, 0], [128, 128])
        o = pl.store(t, [0, 0], o)
        return o

    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        # Chained so every buffer stays live: an unused create would be folded
        # away and the batch would never reach the packing boundary.
        for _ in pl.range(2):
            s0: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s0 = self.kernel(a, s0)
            s1: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s1 = self.kernel(s0, s1)
            s2: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s2 = self.kernel(s1, s2)
            s3: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s3 = self.kernel(s2, s3)
            s4: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s4 = self.kernel(s3, s4)
            s5: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s5 = self.kernel(s4, s5)
            s6: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s6 = self.kernel(s5, s6)
            s7: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s7 = self.kernel(s6, s7)
            s8: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s8 = self.kernel(s7, s8)
            s9: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s9 = self.kernel(s8, s9)
            s10: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s10 = self.kernel(s9, s10)
            s11: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s11 = self.kernel(s10, s11)
            s12: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s12 = self.kernel(s11, s12)
            s13: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s13 = self.kernel(s12, s13)
            s14: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s14 = self.kernel(s13, s14)
            s15: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s15 = self.kernel(s14, s15)
            s16: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s16 = self.kernel(s15, s16)
            s17: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s17 = self.kernel(s16, s17)
            s18: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s18 = self.kernel(s17, s18)
            s19: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            s19 = self.kernel(s18, s19)
            c = self.kernel(s19, c)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        c = self.layer(a, c)
        return c


@pl.program
class _RegionAllocs:
    """A Graph whose body allocates two scratch tensors at the top level.

    Step C hoists both to the call site, so the recorded region carries no
    allocation node at all and the entry allocates the buffers instead.
    """

    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self, x: pl.Tensor[[128, 128], pl.FP32], o: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        t: pl.Tile[[128, 128], pl.FP32] = pl.load(x, [0, 0], [128, 128])
        o = pl.store(t, [0, 0], o)
        return o

    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        s0: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
        s0 = self.kernel(a, s0)
        s1: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
        s1 = self.kernel(s0, s1)
        c = self.kernel(s1, c)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        c = self.layer(a, c)
        return c


def _compile_orch(program, *, platform: str = "a2a3", auto_deps: bool = False) -> str:
    """Compile one program for host_build_graph and return orchestration/main.cpp."""
    out_dir = tempfile.mkdtemp()
    with (
        mock.patch(
            "pypto.backend.pto_backend._compile_pto_module",
            lambda _code, _name, _dir, _planner=None, **_kwargs: _STUB_PTOAS_OUTPUT,
        ),
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
    ):
        ir_compile(
            program,
            skip_ptoas=False,
            platform=platform,
            output_dir=out_dir,
            dump_passes=False,
            analyze_auto_scopes_for_deps=auto_deps,
        )
    return (Path(out_dir) / "orchestration" / "main.cpp").read_text()


@pl.program
class _ScalarValueReads:
    """Read boundary scalar values without changing the graph's task topology."""

    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[512, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        start: pl.Scalar[pl.INDEX],
        n: pl.Scalar[pl.INDEX],
        step: pl.Scalar[pl.INDEX],
        enabled: pl.Scalar[pl.BOOL],
        scale: pl.Scalar[pl.FP32],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        for _ in pl.range(n):
            pass
        for _ in pl.range(start, n + 1, step):
            pass
        if enabled:
            for _ in pl.range(n):
                pass
        if scale > 0.0:
            for _ in pl.range(n):
                pass
        acc = scale
        for _ in pl.range(2):
            acc = acc + 1.0
        if acc > 0.0:
            for _ in pl.range(n):
                pass
        with pl.at(level=pl.Level.CORE_GROUP):
            t: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [n, 0], [128, 128])
            t = pl.mul(t, scale)
            pl.store(t, [0, 0], c)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[512, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        start: pl.Scalar[pl.INDEX],
        n: pl.Scalar[pl.INDEX],
        step: pl.Scalar[pl.INDEX],
        enabled: pl.Scalar[pl.BOOL],
        scale: pl.Scalar[pl.FP32],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        c = self.layer(a, c, start, n, step, enabled, scale)
        return c


def test_graph_scalar_value_reads_compile_and_preserve_task_forwarding(tmp_path):
    orch = _compile_orch(_ScalarValueReads)
    main_cpp = tmp_path / "main.cpp"
    main_cpp.write_text(orch)
    _assert_orchestration_compiles(main_cpp)

    body = _graph_body(orch)
    for slot, (name, cpp_type) in enumerate(
        (("start", "int64_t"), ("n", "int64_t"), ("step", "int64_t"), ("enabled", "bool"), ("scale", "float"))
    ):
        assert f"from_u64<{cpp_type}>(_pypto_graph_config.scalar_{slot})" in body, body
        assert f".scalar_{slot} = to_u64({name})" in _entry_body(orch), orch
    # Reading a value elsewhere must not discard its origin when forwarding it.
    assert re.search(r"float \w+ = from_u64<float>\(_pypto_graph_config.scalar_4\);", body), body
    assert ".add_scalar(n)" in body, body
    assert ".add_scalar(scale)" in body, body


@pl.program
class _MixedScalarUses:
    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        n: pl.Scalar[pl.INDEX],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        scale: pl.Scalar[pl.FP32],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        for _ in pl.range(n):
            pass
        with pl.at(level=pl.Level.CORE_GROUP):
            t = pl.load(a, [0, 0], [128, 128])
            t = pl.mul(t, scale)
            pl.store(t, [0, 0], c)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        n: pl.Scalar[pl.INDEX],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        scale: pl.Scalar[pl.FP32],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        c = self.layer(a, n, c, scale)
        return c


def test_graph_scalar_declarations_and_forwarding_execute_against_runtime(tmp_path):
    """Exercise generated scalar packing with the real runtime's Config keys and inherited handles."""
    orch = _compile_orch(_MixedScalarUses)
    main_cpp = tmp_path / "main.cpp"
    main_cpp.write_text(orch)
    _assert_orchestration_compiles(main_cpp)
    body = _graph_body(orch)
    assert "from_u64<int64_t>(_pypto_graph_config.scalar_0)" in body
    assert ".add_scalar(scale)" in body
    assert "_pypto_graph_config.scalar_1" not in body

    boundary = re.search(r"GraphTaskArgs (\w+);(.*?)rt_submit_graph", _entry_body(orch), re.DOTALL)
    assert boundary is not None, orch
    scalar_packing = "\n".join(
        line for line in boundary[2].splitlines() if re.search(r"\.add_(?:static_)?scalar\(", line)
    )
    assert scalar_packing.count(";") == 2, scalar_packing
    config_definition = re.search(
        r"struct (\w+Config) : simpler::hbg::ConfigBase \{.*?\n\};", orch, re.DOTALL
    )
    assert config_definition is not None, orch
    config_packing = "\n".join(line for line in boundary[2].splitlines() if "_config" in line)
    config_preamble = orch[
        orch.index("static std::vector<uint64_t> pypto_graph_boundary_layout") : orch.index(
            "static void pypto_graph_"
        )
    ]
    source = tmp_path / "scalar_contract.cpp"
    source.write_text(
        f"""#include <cassert>
#include "types.h"
#include "graph_config.h"
#include "host_build_graph/host/graph_boundary_match.h"
{config_preamble}

int main() {{
    uint64_t previous_hash = 0;
    for (int invocation = 0; invocation < 2; ++invocation) {{
        int64_t n = 3 + invocation;
        float scale = invocation == 0 ? 1.25f : -2.5f;
        GraphTaskArgs {boundary[1]};
        {scalar_packing}
        {config_packing}
        const auto config = {boundary[1]}_config;
        assert(from_u64<int64_t>(config.scalar_0) == n);
        assert(config == config);
        assert(config.hash() != previous_hash);
        previous_hash = config.hash();
        auto changed = config;
        changed.scalar_0 = to_u64(n + 1);
        assert(!(config == changed));
        assert(config.hash() != changed.hash());
        GraphTaskArgs args;
        args.gen_scalar_params_from_args({boundary[1]});
        const auto forwarded_scale = args.scalar(1);
        CoreTaskArgs task;
        task.add_scalar(forwarded_scale);
        assert(task.scalar(0).origin() == args.scalar(1).origin());
        uint64_t bits[1];
        task.pack_scalars(bits);
        assert(from_u64<float>(bits[0]) == scale);
    }}
    auto layout = [](uint64_t address, uint64_t start, uint64_t view_offset,
                     uint32_t view_shape, bool alias) {{
        simpler::hbg::Tensor whole{{}};
        whole.buffer.addr = address;
        whole.buffer.size = 256;
        whole.ndims = 1;
        whole.shapes[0] = 32;
        whole.strides[0] = 1;
        whole.start_offset = start;
        simpler::hbg::Tensor view = whole;
        view.buffer.addr = alias ? address : address + 4096;
        view.start_offset = start + view_offset;
        view.shapes[0] = view_shape;
        GraphTaskArgs boundary;
        boundary.add_input(whole);
        boundary.add_input(view);
        return pypto_graph_boundary_layout(boundary);
    }};
    {config_definition[1]} first, relocated, different_view, different_alias, different_shape;
    first.boundary = layout(4096, 0, 32, 8, true);
    relocated.boundary = layout(8192, 16, 32, 8, true);
    different_view.boundary = layout(4096, 0, 64, 8, true);
    different_alias.boundary = layout(4096, 0, 32, 8, false);
    different_shape.boundary = layout(4096, 0, 32, 4, true);
    assert(first == relocated && first.hash() == relocated.hash());
    assert(!(first == different_view) && first.hash() != different_view.hash());
    assert(!(first == different_alias) && first.hash() != different_alias.hash());
    assert(!(first == different_shape) && first.hash() != different_shape.hash());
}}
"""
    )
    repo_root = Path(__file__).resolve().parents[3]
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no C++ compiler available")
    binary = tmp_path / "scalar_contract"
    result = subprocess.run(
        [
            compiler,
            "-std=c++17",
            *_runtime_include_args(repo_root),
            str(source),
            str(repo_root / "runtime/src/common/task_interface/assert_compat.cpp"),
            "-o",
            str(binary),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    result = subprocess.run([str(binary)], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_graph_helper_defines_the_dynamic_dims_its_body_reads():
    """The helper binds its own tensor parameters, so it needs its own symbols.

    The entry emits these from its parameter shapes; a Graph body reading one
    without the matching definition names an undeclared variable.
    """
    body = _graph_body(_compile_orch(_DynDim))
    assert "int64_t N = (int64_t)a.shapes[0];" in body, body
    # The loop that reads it is what makes the definition load-bearing.
    assert "i < N;" in body, body


def test_graph_helper_binds_submit_task_ids():
    """`GenerateSubmitReturnAliases` needs the tuple mappings from
    `OrchestrationInfoCollector`, which the entry sets and the graph instance
    must set too — otherwise the TaskId is never bound and the dependency edge
    inside the region is lost."""
    body = _graph_body(_compile_orch(_SubmitDeps))
    assert "TaskId t1 = task_0_outs.task_id();" in body, body
    assert "] = t1;" in body, body


@pytest.mark.parametrize("site", ["graph-launch", "recorded-task", "graph-predecessor"])
def test_graph_resource_deps(site):
    """Codegen checks submission paths. Simpler validates the predecessor TaskId."""
    inner = "resource_deps" if site == "recorded-task" else "deps"
    outer = "resource_deps" if site == "graph-launch" else "deps"
    after = (
        "out, _ = pl.submit(self.copy, x, out, resource_deps=[done])" if site == "graph-predecessor" else ""
    )
    tensor = "pl.Tensor[[1, 32], pl.FP32]"
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def copy(self, x: {tensor}, out: pl.InOut[{tensor}]) -> {tensor}:
        return pl.store(pl.load(x, [0, 0], [1, 32]), [0, 0], out)

    @pl.function(type=pl.FunctionType.Graph)
    def layer(self, x: {tensor}, out: pl.InOut[{tensor}]) -> {tensor}:
        out, first = pl.submit(self.copy, x, out)
        out, _ = pl.submit(self.copy, x, out, {inner}=[first])
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: {tensor}, out: pl.InOut[{tensor}]) -> {tensor}:
        out, producer = pl.submit(self.copy, x, out)
        out, done = pl.submit(self.layer, x, out, {outer}=[producer])
        {after}
        return out
""")
    if site == "graph-predecessor":
        code = _compile_orch(program, platform="a5")
        assert re.search(r"_resource_deps\[\w+\+\+\] = done;", code)
        assert "rt_submit_task_with_resource_deps(" in code
    else:
        with pytest.raises(PartialCodegenError, match="resource_deps.*Graph"):
            _compile_orch(program, platform="a5")


def _alloc_batch_sizes(body: str) -> list[int]:
    """Operand count of each ``alloc_tensors`` call in @p body, in order."""
    return [len(args.split(",")) for args in re.findall(r"alloc_tensors\(([^)]*)\)", body)]


def test_graph_allocations_are_packed_sixteen_to_a_node():
    """Pins codegen to the node count `LegalizeGraphBoundary` charges it.

    The pass and the verifier both estimate a Graph's recorded node count from
    `alloc_batching::BatchedAllocationNodes`, and reject the region when the
    total leaves `1..GRAPH_MAX_NODES`. That estimate is only correct because
    codegen packs `kAllocTensorsArgs` creates per `alloc_tensors` and lets a
    launch sit between two creates without closing the batch -- which nothing
    on the codegen side asserted, so a change here would desynchronise the two
    silently: an over-count rejects a legal Graph, an under-count admits one the
    runtime then declines to cache and replays as ordinary tasks.

    The counterpart is
    `test_legalize_graph_boundary.py::test_interleaved_allocations_batch_across_the_statement_list`,
    which pins the same 20 creates to 2 nodes on the pass side.
    """
    body = _graph_body(_compile_orch(_BatchedAllocs))
    # 16 + 4, not 20 single-create calls and not a batch closed by each launch.
    assert _alloc_batch_sizes(body) == [16, 4], body
    # The other half of the node total the pass computes: 21 launches + 2
    # allocation nodes. A launch that stopped being emitted would make the
    # batching assertion above pass while the totals still diverged.
    assert body.count("rt_submit_") == 21, body


@pl.program
class _SwappedReturns:
    """A Graph returning its two InOut params in the reverse of their declared order.

    `InOutUseDiscipline` requires the caller to read a written param through the
    call's return value, so a Graph that writes several InOut params returns them
    all -- and nothing forces that return order to match the parameter order.
    """

    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        x: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        y: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> tuple[pl.Tensor[[128, 128], pl.FP32], pl.Tensor[[128, 128], pl.FP32]]:
        with pl.at(level=pl.Level.CORE_GROUP):
            t: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [0, 0], [128, 128])
            pl.store(t, [0, 0], x)
            u: pl.Tile[[128, 128], pl.FP32] = pl.add(t, t)
            pl.store(u, [0, 0], y)
        return y, x

    @pl.function(type=pl.FunctionType.InCore)
    def consume(
        self,
        u: pl.Tensor[[128, 128], pl.FP32],
        v: pl.Tensor[[128, 128], pl.FP32],
        o: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        tu: pl.Tile[[128, 128], pl.FP32] = pl.load(u, [0, 0], [128, 128])
        tv: pl.Tile[[128, 128], pl.FP32] = pl.load(v, [0, 0], [128, 128])
        s: pl.Tile[[128, 128], pl.FP32] = pl.add(tu, tv)
        return pl.store(s, [0, 0], o)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        out: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        # Freshly created region tensors, not entry params: with entry params the
        # compiler resolves the aliasing without emitting a binding at all, and
        # the mis-binding stays invisible.
        for _i in pl.range(2):
            p: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            q: pl.Tensor[[128, 128], pl.FP32] = pl.create_tensor([128, 128], pl.FP32)
            qq, pp = self.layer(a, p, q)
            out = self.consume(qq, pp, out)
        return out


def _task_args(entry: str, params_var: str) -> list[str]:
    """The `add_input` / `add_inout` operands of the @p params_var argument block."""
    block = re.search(rf"{params_var};(.*?)rt_submit_", entry, re.S)
    assert block is not None, entry
    return re.findall(r"add_(?:input|inout)\((\w+)\)", block.group(1))


def test_multi_param_graph_returns_bind_to_the_right_call_site_tensors():
    """Return position j binds the arg of the param j *returns*, not the j-th Out param.

    `layer` returns `(y, x)`, so `qq, pp = layer(a, p, q)` means `qq` aliases `q`
    and `pp` aliases `p`. While Graph was excluded from `NormalizeReturnOrder`'s
    param-return canonicalization, the return->param map came back all-nullopt and
    codegen guessed positionally -- return 0 to the first Out/InOut param (`x`) --
    binding every result to the wrong tensor with no diagnostic (#2601). Both
    sides are same-shaped tensors, so nothing downstream notices; the numbers just
    come out wrong.
    """
    entry = _entry_body(_compile_orch(_SwappedReturns))

    # The launch itself is unremarkable: args in parameter order.
    assert _task_args(entry, "GraphTaskArgs params_t0")[1:] == ["p", "q"], entry

    # The consumer is where the mapping shows. `consume(qq, pp, out)` must read
    # qq -> q and pp -> p; `["p", "q"]` here is exactly the swap this fixes.
    assert _task_args(entry, "CoreTaskArgs params_t1")[:2] == ["q", "p"], entry


@pytest.mark.parametrize("pair", [False, True], ids=["single", "tuple"])
def test_hoisted_graph_result_preserves_compiler_dependency(pair):
    """The downstream manual dependency must capture the widened launch's task ID."""
    tensor = "pl.Tensor[[128, 128], pl.FP32]"
    extra = f", other: pl.InOut[{tensor}]" if pair else ""
    results = f"tuple[{tensor}, {tensor}]" if pair else tensor
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def copy(self, x: {tensor}, dst: pl.InOut[{tensor}]) -> {tensor}:
        t = pl.load(x, [0, 0], [128, 128])
        dst = pl.store(t, [0, 0], dst)
        return dst

    @pl.function(type=pl.FunctionType.Graph)
    def layer(self, a: {tensor}, out: pl.InOut[{tensor}]{extra}) -> {results}:
        scratch = pl.create_tensor([128, 128], pl.FP32)
        scratch = self.copy(a, scratch)
        out = self.copy(scratch, out)
        {"other = self.copy(scratch, other)" if pair else ""}
        return {"out, other" if pair else "out"}

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: {tensor}, out: pl.InOut[{tensor}]{extra}, dst: pl.InOut[{tensor}]):
        produced = self.layer(a, out{", other" if pair else ""})
        self.copy({"produced[0]" if pair else "produced"}, dst)
""")
    entry = _entry_body(_compile_orch(program, auto_deps=True))
    launch = re.search(r"(task_\d+_outs)\.set_task_id\(rt_submit_graph\(", entry)
    assert launch, entry
    assert "ScopeMode::MANUAL" in entry and ".add_no_dep(ext_out)" in entry, entry
    dep = re.search(r"params_t\d+_deps\[params_t\d+_deps_count\+\+\] = (\w+);", entry)
    assert dep, entry
    assert f"{dep[1]} = {launch[1]}.task_id();" in entry[launch.end() : dep.start()], entry


def test_a_region_allocation_is_hoisted_to_the_call_site():
    """Step C: the recorded region allocates nothing; the entry does it instead.

    The graph heap is never reclaimed mid-run, so an allocation the region makes
    for itself is held for the whole run and the live set grows with the number
    of submissions. Moving it to the call site puts it back on the ordinary
    reclaimable heap.

    Asserted on the emitted C++ rather than on the pass's parameter list because
    the two halves have to agree: the buffer has to leave the region *and*
    arrive as a boundary tensor the launch declares as an output. Declared
    ``add_input``, the launch would not register as a writer of it.
    """
    orch = _compile_orch(_RegionAllocs)
    body = _graph_body(orch)
    assert "alloc_tensors(" not in body, body
    # Both scratch buffers arrive as boundary tensors, after the two the user
    # wrote. They are appended, so the original indices do not move.
    assert "const Tensor& a = args.tensor(0).ref();" in body, body
    assert "const Tensor& c = args.tensor(1).ref();" in body, body
    assert "const Tensor& s0 = args.tensor(2).ref();" in body, body
    assert "const Tensor& s1 = args.tensor(3).ref();" in body, body

    entry = _entry_body(orch)
    assert "alloc_tensors(" in entry, entry
    # `InOut`, not `Input`: the region writes them, and a caller that hoisted the
    # allocation out of its own loop needs successive launches ordered.
    assert entry.count(".add_inout(s0") == 1, entry
    assert entry.count(".add_inout(s1") == 1, entry


@pl.program
class _ScopeEscapingWriteback:
    """A Graph whose boundary tensor is written twice inside a ``manual_scope``
    and then read by a launch placed *after* the block."""

    @pl.function(type=pl.FunctionType.InCore)
    def accum(
        self,
        a: pl.Tensor[[512, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        base: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        t: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [base, 0], [128, 128])
        pl.store(t, [0, 0], c)
        return c

    @pl.function(type=pl.FunctionType.InCore)
    def sink(
        self,
        a: pl.Tensor[[512, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        t: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [256, 0], [128, 128])
        pl.store(t, [0, 0], c)
        return c

    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[512, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        layer_idx: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        with pl.manual_scope():
            c, t0 = pl.submit(self.accum, a, c, 0)
            c, _t1 = pl.submit(self.accum, a, c, 128, deps=[t0])
        c = self.sink(a, c)
        return c

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[512, 128], pl.FP32],
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        for i in pl.range(4):
            c = self.layer(a, c, i)
        return c


def test_a_boundary_writeback_never_becomes_a_block_scoped_rename():
    """Issue #2605: the second writer's rename fell out of C++ scope.

    A Graph body is emitted with an empty ``param_name_set``, so its parameter
    names were absent from ``declared_var_names_``. The first writeback SSA
    rename of ``c`` then took the parameter's own name and — because it was
    reserved inside a ``pl.manual_scope`` — registered it in
    ``manual_local_names_``. From there the parameter read as scope-*local*, so
    the second writeback could no longer collapse onto it and minted
    ``const Tensor& c__ssa_v2 = c;`` inside the block. The post-block launch
    named it, and the orchestration ``.cpp`` failed to compile with
    ``'c__ssa_v2' was not declared in this scope``.

    Every reference must resolve to the parameter, which is what the same kernel
    emits on the non-Graph path.
    """
    orch = _compile_orch(_ScopeEscapingWriteback)
    body = _graph_body(orch)
    assert _out_of_scope_tensor_refs(orch) == [], orch
    # No alias is minted at all: writer and post-block reader name the parameter.
    assert not re.search(r"const Tensor&\s+c__\w+\s*=", body), body
    assert body.count("add_inout(c);") == 3, body


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
@pytest.mark.parametrize("scope", [False, True], ids=["explicit", "scope"])
@pytest.mark.parametrize("context", ["external", "local", "prior", "sequential", "inout"])
def test_graph_existing_output_keeps_call_site_dependency_semantics(tmp_path, platform, scope, context):
    """Write-only Graph signatures must not force every call to InOut.

    Both authoring forms must reach the existing direction rules: fresh outputs
    use add_output(Tensor), while prior writers, sequential reuse and explicit
    caller InOut preserve ordering. Compile against each platform's runtime ABI.
    """
    output_type = "pl.InOut" if context == "inout" else "pl.Out"
    output_param = "" if context == "local" else f", out: {output_type}[pl.Tensor[[128, 128], pl.FP32]]"
    prefix = "        out = pl.create_tensor([128, 128], dtype=pl.FP32)\n" if context == "local" else ""
    if context == "prior":
        prefix += "        out = self.copy(a, out)\n"
    if scope:
        launch = '        with pl.graph("layer"):\n            result = self.copy(a, out)\n'
    else:
        launch = "        result = self.layer(a, out)\n"
    if context == "sequential":
        launch = "        for i in pl.range(2):\n" + "".join(f"    {line}\n" for line in launch.splitlines())
        launch += "            out = result\n"
    returned = "out" if context == "sequential" else "result"
    return_type = "" if context == "local" else " -> pl.Tensor[[128, 128], pl.FP32]"
    return_stmt = "" if context == "local" else f"        return {returned}"
    graph = (
        ""
        if scope
        else """
    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        result = self.copy(a, out)
        return result
"""
    )
    program = pl.parse_program(f"""@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def copy(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        x = pl.load(a, [0, 0], [128, 128])
        return pl.store(x, [0, 0], out)
{graph}
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[128, 128], pl.FP32]{output_param}){return_type}:
{prefix}{launch}{return_stmt}
""")
    orch = _compile_orch(program, platform=platform)
    entry = _entry_body(orch)
    launch_args = re.search(r"GraphTaskArgs (\w+);(.*?)rt_submit_graph", entry, re.S)
    assert launch_args is not None, entry
    methods = re.findall(rf"{launch_args.group(1)}\.add_(input|output|inout)\(", launch_args.group(2))
    expected = "output" if context in {"external", "local"} else "inout"
    assert methods == ["input", expected], entry
    assert "TensorCreateInfo" not in launch_args.group(2), entry
    main_cpp = tmp_path / "main.cpp"
    main_cpp.write_text(orch)
    _assert_orchestration_compiles(main_cpp, arch=platform)


@pytest.mark.parametrize("platform", ["a2a3", "a5"])
@pytest.mark.parametrize("inout", [False, True])
def test_graph_hoisted_write_only_view_remains_an_existing_output(tmp_path, platform, inout):
    """A late-hoisted Out view must publish a writer, never become add_input.

    Any dependency promotion on the original root remains present alongside
    the added view. Changing the caller contract must not change view ownership.
    """
    output_type = "pl.InOut" if inout else "pl.Out"
    program = pl.parse_program(f"""@pl.program
class P:
    @pl.function(type=pl.FunctionType.InCore)
    def copy(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[128, 128], pl.FP32]],
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        x = pl.load(a, [0, 0], [128, 128])
        return pl.store(x, [0, 0], out)

    @pl.function(type=pl.FunctionType.Graph)
    def layer(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        out: pl.Out[pl.Tensor[[256, 128], pl.FP32]],
        row: pl.Scalar[pl.INDEX],
    ) -> pl.Tensor[[256, 128], pl.FP32]:
        view = pl.slice(out, [128, 128], [row, 0])
        result = self.copy(a, view)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self,
        a: pl.Tensor[[128, 128], pl.FP32],
        out: {output_type}[pl.Tensor[[256, 128], pl.FP32]],
    ) -> pl.Tensor[[256, 128], pl.FP32]:
        result = self.layer(a, out, 128)
        return result
""")
    orch = _compile_orch(program, platform=platform)
    entry = _entry_body(orch)
    launch_args = re.search(r"GraphTaskArgs (\w+);(.*?)rt_submit_graph", entry, re.S)
    assert launch_args is not None, entry
    methods = re.findall(rf"{launch_args.group(1)}\.add_(input|output|inout)\(", launch_args.group(2))
    assert methods == ["input", "inout" if inout else "output", "output"], entry
    main_cpp = tmp_path / "main.cpp"
    main_cpp.write_text(orch)
    _assert_orchestration_compiles(main_cpp, arch=platform)


def _pipe_metadata_launch_width(width_kind):
    if width_kind == "metadata-symbol":
        return "", "profile_rows"
    if width_kind == "metadata-alias":
        return "        width = pl.tensor.dim(profile, 0)\n        alias = width\n", "alias"
    return "", "pl.tensor.dim(profile, 0)"


def _plug_pipe_launch_count(expression, width_kind, core_num, runtime_query, body):
    if width_kind == "literal":
        return expression
    if width_kind.startswith("metadata"):
        # Evaluate the caller expression with this group's representative extent.
        extent = r"(?:\(int64_t\))?(?:orch_args\.tensor\(0\)\.ref\(\)|(?:ext_)?profile)\.shapes\[0\]"
        result, count = re.subn(extent, str(core_num), expression)
        assert count == 1, expression
        return result
    # Hoisting emits a query, and the C++ integration check catches local names.
    assert runtime_query in expression, expression
    if width_kind == "aiv-capped-alias":
        query = re.escape(runtime_query)
        value = rf"(?:static_cast<\w+>\({query}\)|{query})"
        bounded = rf"std::min<\w+>\((?:20,{value}|{value},20)\)"
        assert re.search(bounded, expression), expression
        assert "std::min<" in body and "20" in body, body
        return re.sub(bounded, str(core_num), expression)
    return expression.replace(runtime_query, str(core_num))


@pytest.mark.parametrize(
    ("record_graph", "width_kind"),
    [
        (False, "literal"),
        *[
            (True, kind)
            for kind in (
                "literal",
                "cluster",
                "cluster-alias",
                "aiv",
                "aiv-alias",
                "aiv-capped-alias",
                "metadata",
                "metadata-alias",
                "metadata-symbol",
                "guarded-divisor",
            )
        ],
    ],
)
@pytest.mark.parametrize("manual", [False, True], ids=["spmd-scope", "manual-submit"])
def test_gm_pipe_capacity_follows_each_launch_through_graph_boundary(
    tmp_path, record_graph, manual, width_kind
):
    """Hoisted pipe storage keeps its own layout and SPMD block count.

    These are deliberately different groups: sizing both caller allocations from
    one group, or losing the block count after Graph hoisting, must fail here.
    The eager cases keep the existing allocation contract as a control.
    """
    scope_type = "Graph" if record_graph else "Inline"
    launches = (
        """        with pl.manual_scope():
            out, small_done = pl.spmd_submit(self.small_group, out, core_num=8)
            out, large_done = pl.spmd_submit(self.large_group, out, core_num=2, deps=[small_done])
"""
        if manual
        else """        with pl.spmd(8):
            out = self.small_group(out)
        with pl.spmd(2):
            out = self.large_group(out)
"""
    )
    resource = ""
    runtime_query = ""
    if width_kind == "guarded-divisor":
        resource = "        cohort = pl.system.available_cluster_count()\n"
        launches = (
            """        with pl.manual_scope():
            first_out, first = pl.spmd_submit(self.small_group, out, core_num=1)
            if cohort > 1:
                blocks = 20 // (cohort - 1)
                _updated, _last = pl.spmd_submit(self.large_group, first_out, core_num=blocks, deps=[first])
"""
            if manual
            else """        with pl.spmd(1):
            first_out = self.small_group(out)
        if cohort > 1:
            blocks = 20 // (cohort - 1)
            with pl.spmd(blocks):
                _updated = self.large_group(first_out)
"""
        )
    metadata_width = width_kind.startswith("metadata")
    profile_param = ""
    profile_arg = ""
    profile_symbol = ""
    if metadata_width:
        profile_param = "profile: pl.Tensor[[profile_rows, 1], pl.FP32], "
        profile_arg = "profile, "
        profile_symbol = 'profile_rows = pl.dynamic("profile_rows")\n'
        resource, width = _pipe_metadata_launch_width(width_kind)
        launches = launches.replace("core_num=8", f"core_num={width}")
        launches = launches.replace("core_num=2", f"core_num={width}")
        launches = launches.replace("pl.spmd(8)", f"pl.spmd({width})")
        launches = launches.replace("pl.spmd(2)", f"pl.spmd({width})")
    elif width_kind not in ("literal", "guarded-divisor"):
        query = "available_cluster_count" if width_kind.startswith("cluster") else "available_aiv_count"
        width = f"pl.system.{query}()"
        runtime_query = f"rt_{query}()"
        if width_kind == "aiv-capped-alias":
            resource = "        cap = 20\n"
            width = f"pl.min(cap, {width})"
        if width_kind.endswith("-alias"):
            resource += f"        width = {width}\n        alias = width\n"
            width = "alias"
        launches = launches.replace("core_num=8", f"core_num={width}")
        launches = launches.replace("core_num=2", f"core_num={width}")
        launches = launches.replace("pl.spmd(8)", f"pl.spmd({width})")
        launches = launches.replace("pl.spmd(2)", f"pl.spmd({width})")
    program = pl.parse_program(f"""{profile_symbol}@pl.program
class PipeCapacities:
    @pl.function(type=pl.FunctionType.AIC)
    def small_cube(self):
        buf = pl.reserve_buffer(name="small_v2c_slot_buffer", size=4096, base=pl.AUTO)
        pl.aic_initialize_pipe(pl.const(0, pl.INT32), buf, dir_mask=2, slot_size=512)

    @pl.function(type=pl.FunctionType.AIV)
    def small_vector(self, out: pl.InOut[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        peer = pl.import_peer_buffer(name="small_v2c_slot_buffer", peer_func="small_cube")
        pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer, dir_mask=2, slot_size=512)
        tile = pl.load(out, [0, 0], [64, 64])
        out = pl.store(pl.add(tile, 1.0), [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Group)
    def small_group(self, out: pl.InOut[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        self.small_cube()
        out = self.small_vector(out)
        return out

    @pl.function(type=pl.FunctionType.AIC)
    def large_cube(self):
        buf0 = pl.reserve_buffer(name="large_v2c_slot_buffer_0", size=8192, base=pl.AUTO)
        buf1 = pl.reserve_buffer(name="large_v2c_slot_buffer_1", size=16384, base=pl.AUTO)
        pl.aic_initialize_pipe(pl.const(0, pl.INT32), buf0, dir_mask=2, slot_size=1024, id=0)
        pl.aic_initialize_pipe(pl.const(0, pl.INT32), buf1, dir_mask=2, slot_size=2048, id=1)

    @pl.function(type=pl.FunctionType.AIV)
    def large_vector(self, out: pl.InOut[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        peer0 = pl.import_peer_buffer(name="large_v2c_slot_buffer_0", peer_func="large_cube")
        peer1 = pl.import_peer_buffer(name="large_v2c_slot_buffer_1", peer_func="large_cube")
        pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer0, dir_mask=2, slot_size=1024, id=0)
        pl.aiv_initialize_pipe(pl.const(0, pl.INT32), peer1, dir_mask=2, slot_size=2048, id=1)
        tile = pl.load(out, [0, 0], [64, 64])
        out = pl.store(pl.add(tile, 1.0), [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Group)
    def large_group(self, out: pl.InOut[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        self.large_cube()
        out = self.large_vector(out)
        return out

    @pl.function(type=pl.FunctionType.{scope_type})
    def layer(self, {profile_param}out: pl.InOut[pl.Tensor[[64, 64], pl.FP32]]
    ) -> pl.Tensor[[64, 64], pl.FP32]:
{resource}{launches}
        return out
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, {profile_param}out: pl.InOut[pl.Tensor[[64, 64], pl.FP32]]
    ) -> pl.Tensor[[64, 64], pl.FP32]:
        out = self.layer({profile_arg}out)
        return out
""")
    expected = (
        pytest.raises(ValueError, match="core_num cannot be proven safe and strictly positive")
        if width_kind == "guarded-divisor"
        else nullcontext()
    )
    with (
        mock.patch("pypto.backend.pto_backend._compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT),
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
        expected,
    ):
        ir_compile(
            program,
            skip_ptoas=False,
            backend_type=BackendType.Ascend910,
            output_dir=str(tmp_path),
            dump_passes=False,
        )
    if width_kind == "guarded-divisor":
        return
    source = tmp_path / "orchestration/main.cpp"
    orch = source.read_text()
    entry = _entry_body(orch)
    body = _graph_body(orch) if record_graph else entry
    if record_graph:
        assert "alloc_tensors(" not in body, body
        graph_args = re.search(r"GraphTaskArgs (\w+);", entry)
        assert graph_args is not None, entry
        caller_tensors = _task_args(entry, f"GraphTaskArgs {graph_args.group(1)}")
    allocations = set()
    # Default slot_num=8, one direction, FP32 storage: 512*8/4 and
    # (1024*8+2048*8)/4 elements per block, respectively.
    for group, per_block, core_num in [("small_group", 1024, 8), ("large_group", 6144, 2)]:
        launch = re.search(rf"// Group {group}: MixedKernels(.*?)rt_submit_task\(\w+, (\w+)\);", body, re.S)
        assert launch is not None, body
        params = launch.group(2)
        if width_kind == "literal":
            assert f"{params}.launch_spec.set_block_num({core_num});" in launch.group(1), body
        elif metadata_width:
            assert "shapes[0]" in body, body
        else:
            assert runtime_query in body, body
        pipe = re.search(rf"{params}\.add_output\((gm_pipe_buffer_\w+)\);", launch.group(1))
        assert pipe is not None, launch.group(1)
        caller_pipe = pipe.group(1)
        if record_graph:
            binding = re.search(rf"const Tensor& {caller_pipe} = args.tensor\((\d+)\).ref\(\);", body)
            assert binding is not None, body
            caller_pipe = caller_tensors[int(binding.group(1))]
        allocations.add(caller_pipe)
        shape = re.search(rf"{caller_pipe}_ci_shapes\[1\]\s*=\s*\{{([^}}]+)\}};", entry)
        assert shape is not None, entry
        expression = re.sub(r"\s+", "", shape.group(1)).replace("static_cast<uint32_t>", "")
        expression = _plug_pipe_launch_count(expression, width_kind, core_num, runtime_query, body)
        factors = expression.replace("(", "").replace(")", "").split("*")
        assert all(factor.isdigit() for factor in factors), expression
        capacity = 1
        for factor in factors:
            capacity *= int(factor)
        assert capacity == per_block * core_num, (group, expression, per_block, core_num)
    assert len(allocations) == 2, orch
    _assert_orchestration_compiles(source)


@pytest.mark.parametrize("trip_count", [2, 8])
def test_unrolled_graph_hoists_have_distinct_parameter_names(tmp_path, trip_count):
    """Unrolled locals have distinct identities but may share their name hint.

    Graph boundary legalization hoists each derived row offset into a parameter.
    Naming every parameter after that shared hint emitted duplicate C++ bindings.
    Check all offsets survive and type-check the actual orchestration headers.
    """

    @pl.program
    class UnrolledGraph:
        @pl.function(type=pl.FunctionType.Graph)
        def stage(
            self,
            a: pl.Tensor[[512, 128], pl.FP32],
            c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
            layer: pl.Scalar[pl.INDEX],
        ) -> pl.Tensor[[128, 128], pl.FP32]:
            for offset in pl.unroll(trip_count):
                base = layer * 128 + offset * 16
                with pl.at(level=pl.Level.CORE_GROUP):
                    value: pl.Tile[[128, 128], pl.FP32] = pl.load(a, [base, 0], [128, 128])
                    pl.store(value, [0, 0], c)
            return c

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            a: pl.Tensor[[512, 128], pl.FP32],
            c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        ) -> pl.Tensor[[128, 128], pl.FP32]:
            c = self.stage(a, c, 0)
            return c

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        ir_compile(
            UnrolledGraph,
            skip_ptoas=True,
            platform="a2a3",
            output_dir=str(tmp_path),
        )
    main_cpp = tmp_path / "orchestration/main.cpp"
    names = re.findall(r"const auto (\w+) = args.scalar\(", main_cpp.read_text())
    assert len(names) == trip_count + 1
    assert len(set(names)) == len(names)
    _assert_orchestration_compiles(main_cpp)


def test_graph_specialization_suffixes_keep_distinct_cpp_symbols(tmp_path):
    @pl.program
    class Variants:
        @pl.function(type=pl.FunctionType.Graph)
        def stage(
            self, a: pl.Tensor[[16, 32], pl.FP32], out: pl.InOut[pl.Tensor[[16, 32], pl.FP32]]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            with pl.at(level=pl.Level.CORE_GROUP):
                value = pl.load(a, [0, 0], [16, 32])
                pl.store(pl.mul(value, 2), [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Graph)
        def stage__2(
            self, a: pl.Tensor[[16, 32], pl.FP32], out: pl.InOut[pl.Tensor[[16, 32], pl.FP32]]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            with pl.at(level=pl.Level.CORE_GROUP):
                value = pl.load(a, [0, 0], [16, 32])
                pl.store(pl.mul(value, 3), [0, 0], out)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, a: pl.Tensor[[16, 32], pl.FP32], out: pl.InOut[pl.Tensor[[16, 32], pl.FP32]]
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            out = self.stage(a, out)
            out = self.stage__2(a, out)
            return out

    source = _compile_orch(Variants)
    symbols = re.findall(r"static void (pypto_graph_\w+)\(", source)
    assert len(symbols) == 2
    assert len(set(symbols)) == 2
    generated = tmp_path / "variants.cpp"
    generated.write_text(source)
    _assert_orchestration_compiles(generated)


def test_graph_dynamic_extent_uses_unique_parameter_binding(tmp_path):
    extent = pl.dynamic("N")

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.AIV)
        def kernel(
            self,
            left: pl.Tensor[[16, 32], pl.FP32],
            right: pl.Tensor[[extent, 32], pl.FP32],
            size: pl.Scalar[pl.INDEX],
        ):
            pass

        @pl.function(type=pl.FunctionType.Graph)
        def layer(
            self,
            a__ssa_v0: pl.Tensor[[16, 32], pl.FP32],
            a__ssa_v1: pl.Tensor[[extent, 32], pl.FP32],
        ):
            self.kernel(a__ssa_v0, a__ssa_v1, extent)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            left: pl.Tensor[[16, 32], pl.FP32],
            right: pl.Tensor[[extent, 32], pl.FP32],
        ):
            self.layer(left, right)

    backend.reset_for_testing()
    backend.set_backend_type(BackendType.Ascend910)
    try:
        with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
            source = _generate_orch_code(Prog)
        body = source[
            source.index("static void pypto_graph_layer") : source.index("aicpu_orchestration_entry")
        ]
        declaration = re.search(r"int64_t N\s*=\s*([^;]+);", body)
        assert declaration is not None, body
        assert "a_1.shapes[0]" in declaration.group(1), body
        cpp = tmp_path / "main.cpp"
        cpp.write_text(source)
        _assert_orchestration_compiles(cpp)
    finally:
        backend.reset_for_testing()


def test_graph_distributed_context_is_replay_linked(tmp_path):
    """A new window context must reach kernels on replay, not freeze at record."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.Graph)
        def publish(self, signal: pld.DistributedTensor[[16], pl.INT32]):
            with pl.at(level=pl.Level.CORE_GROUP):
                pld.system.notify(
                    target=signal,
                    peer=0,
                    offsets=[0],
                    value=1,
                    op=pld.NotifyOp.AtomicAdd,
                )
            return signal

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, signal: pld.DistributedTensor[[16], pl.INT32]):
            signal = self.publish(signal)
            return signal

    orch = _compile_orch(Prog)
    body = orch[orch.index("static void pypto_graph_publish") : orch.index("aicpu_orchestration_entry")]
    # A synchronous publisher must preserve peer ordering even with no
    # completion condition of its own.
    assert orch.count("set_phase_anchor") == 1
    assert body.index(".launch_spec.set_phase_anchor(true);") < body.index("rt_submit_aiv_task(")
    assert "set_may_defer" not in orch
    assert "const auto signal_ctx = args.scalar(0);" in body
    assert re.search(r"\.add_scalar\(signal_ctx\)", body)
    # Encoding the pointer as a construction value would make every window
    # address a distinct recording, or retain the first address on replay.
    assert "from_u64<uint64_t>" not in body
    cpp = tmp_path / "main.cpp"
    cpp.write_text(orch)
    _assert_orchestration_compiles(cpp)


def test_graph_communication_context_alias_is_replay_linked(tmp_path):
    # Start at the post-MaterializeDistTensorCtx boundary: each device
    # DistributedTensor has exactly one companion CommCtx argument.
    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.AIV)
        def notify(self, signal: pld.DistributedTensor[[16], pl.INT32], signal_ctx: pld.CommCtx):
            peer = pld.system.rank(signal_ctx)
            pld.system.notify(signal, peer, [0], 1, op=pld.NotifyOp.AtomicAdd)

        @pl.function(type=pl.FunctionType.Graph)
        def publish(self, signal: pld.DistributedTensor[[16], pl.INT32], signal_ctx: pld.CommCtx):
            ctx = signal_ctx
            forwarded = ctx
            self.notify(signal, forwarded)
            return signal

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, signal: pld.DistributedTensor[[16], pl.INT32], signal_ctx: pld.CommCtx):
            signal = self.publish(signal, signal_ctx)
            return signal

    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        directed = passes.derive_call_directions()(Prog)
        legalized = passes.legalize_graph_boundary()(directed)
        lowered = passes.materialize_runtime_scopes()(legalized)
        main = lowered.get_function("main")
        assert main is not None
        orch = codegen.generate_orchestration(lowered, main).code

    body = orch[orch.index("static void pypto_graph_publish") : orch.index("aicpu_orchestration_entry")]
    assert "const auto signal_ctx = args.scalar(0);" in body
    assert re.search(r"\.add_scalar\(signal_ctx\)", body)
    assert "from_u64<uint64_t>" not in body
    cpp = tmp_path / "main.cpp"
    cpp.write_text(orch)
    _assert_orchestration_compiles(cpp)


def test_graph_submit_keeps_completion_and_manual_dependency_edges(tmp_path):
    """A manual producer, recorded Graph, and consumer chain through TaskIds.

    The Graph returns an alias of caller-owned storage. Its additional submit
    result is the OUTER completion id, including on the first recording, so no
    recorded-internal TaskId or array escapes the region.
    """

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def increment(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            t = pl.load(c, [0, 0], [128, 128])
            return pl.store(pl.add(t, 1.0), [0, 0], c)

        @pl.function(type=pl.FunctionType.Graph)
        def layer(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            with pl.at(level=pl.Level.CORE_GROUP):
                t = pl.load(c, [0, 0], [128, 128])
                pl.store(pl.add(t, 1.0), [0, 0], c)
            return c

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            with pl.manual_scope():
                c, producer = pl.submit(self.increment, c)
                c, graph_done = pl.submit(self.layer, c, deps=[producer])
                c, _ = pl.submit(self.increment, c, deps=[graph_done])
            return c

    with (
        mock.patch("pypto.backend.pto_backend._compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT),
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
    ):
        ir_compile(Before, skip_ptoas=False, platform="a2a3", output_dir=str(tmp_path), dump_passes=False)
    source = tmp_path / "orchestration/main.cpp"
    _assert_orchestration_compiles(source)
    entry = _entry_body(source.read_text())
    assert "rt_submit_graph(&pypto_graph_layer" in entry
    assert "TaskOutputTensors task_1_outs;" in entry
    assert "task_1_outs.set_task_id(rt_submit_graph(" in entry
    assert "params_t1.set_dependencies(" in entry
    assert "TaskId graph_done = task_1_outs.task_id();" in entry


@pytest.mark.parametrize("arch", ["a2a3", "a5"])
def test_graph_scope_captures_outer_completion_and_keeps_dependencies(tmp_path, arch):
    """Scope syntax reaches the existing Graph Submit codegen, not a new ABI."""

    @pl.program
    class ScopeChain:
        @pl.function(type=pl.FunctionType.InCore)
        def increment(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            t = pl.load(c, [0, 0], [128, 128])
            return pl.store(pl.add(t, 1.0), [0, 0], c)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            with pl.manual_scope():
                c, seed = pl.submit(self.increment, c)
                with pl.graph("layer", deps=[seed]) as done:
                    c, first = pl.submit(self.increment, c)
                    c, second = pl.submit(self.increment, c, deps=[first])
                c, consumer = pl.submit(self.increment, c, deps=[done])
            return c

    with (
        mock.patch("pypto.backend.pto_backend._compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT),
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
    ):
        ir_compile(
            ScopeChain,
            skip_ptoas=False,
            backend_type=BackendType.Ascend910 if arch == "a2a3" else BackendType.Ascend950,
            output_dir=str(tmp_path),
            dump_passes=False,
        )
    source = tmp_path / "orchestration/main.cpp"
    _assert_orchestration_compiles(source, arch=arch)
    entry = _entry_body(source.read_text())
    launch = re.search(r"GraphTaskArgs (\w+);(.*?)rt_submit_graph\(&pypto_graph_layer", entry, re.S)
    assert launch is not None, entry
    # A5 requires a bucket even without a DSL hint. A2/A3 has no options type.
    if arch == "a5":
        assert "simpler::hbg::GraphSubmitOptions{static_cast<uint64_t>(0)}" in entry
    else:
        assert "GraphSubmitOptions" not in entry
    assert f"{launch.group(1)}.set_dependencies(" in launch.group(2), entry
    assert re.search(r"TaskId done\w* = task_\d+_outs\.task_id\(\);", entry), entry


@pytest.mark.parametrize("hbg_first", [False, True], ids=["tmr-first", "hbg-first"])
def test_same_program_compiles_for_both_graph_paths(tmp_path, monkeypatch, hbg_first):
    """Check ordinary launches, explicit edges and aliases after TMR expansion."""

    @pl.program
    class Pipeline:
        @pl.function(type=pl.FunctionType.InCore)
        def copy(
            self, source: pl.Tensor[[16, 16], pl.FP32], target: pl.Out[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            return pl.store(pl.load(source, [0, 0], [16, 16]), [0, 0], target)

        @pl.function(type=pl.FunctionType.InCore)
        def accumulate(
            self, source: pl.Tensor[[16, 16], pl.FP32], target: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            x = pl.load(source, [0, 0], [16, 16])
            y = pl.load(target, [0, 0], [16, 16])
            return pl.store(pl.add(x, y), [0, 0], target)

        @pl.function(type=pl.FunctionType.Graph)
        def layer(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            a: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            b: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP32], pl.Tensor[[16, 16], pl.FP32]]:
            tmp = pl.create_tensor([16, 16], dtype=pl.FP32)
            tmp, ready = pl.submit(self.copy, x, tmp)
            barrier = pl.system.task_dummy(deps=[ready])
            a, _first = pl.submit(self.accumulate, tmp, a, deps=[barrier])
            b, _second = pl.submit(self.accumulate, tmp, b, deps=[barrier])
            return a, b

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP32],
            a: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            b: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
        ) -> tuple[pl.Tensor[[16, 16], pl.FP32], pl.Tensor[[16, 16], pl.FP32]]:
            first, second = a, b
            for i in pl.range(4):
                first, second = self.layer(x, first, second)
                with pl.graph("finish"):
                    first = self.accumulate(x, first)
                    second = self.accumulate(x, second)
            return a, b

    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *_args, **_kwargs: _STUB_PTOAS_OUTPUT)
    original = Pipeline.as_python()
    tmr, hbg = passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER, passes.RuntimeKind.HOST_BUILD_GRAPH
    for runtime in (hbg, tmr) if hbg_first else (tmr, hbg):
        name = passes.runtime_kind_to_name(runtime)
        output_dir = tmp_path / name
        with passes.PassContext([], runtime=runtime):
            compiled = ir_compile(Pipeline, output_dir=str(output_dir), dump_passes=False)

        assert Pipeline.as_python() == original
        assert isinstance(compiled, CompiledProgram)
        metadata = compiled._artifact.metadata
        assert metadata is not None
        assert metadata.return_aliases == (1, 2)
        source = output_dir / "orchestration" / "main.cpp"
        orch = source.read_text()
        _assert_orchestration_compiles(source, runtime_name=name)
        assert f'"runtime": "{name}"' in (output_dir / "kernel_config.py").read_text()
        assert orch.count("rt_submit_aiv_task(") == 5, orch
        assert "rt_submit_dummy_task(" in orch, orch
        assert orch.count("set_dependencies(") >= 3, orch
        assert "for (int64_t" in _entry_body(orch), orch
        if runtime == tmr:
            assert "GraphTaskArgs" not in orch
            assert "rt_submit_graph" not in orch
            assert "alloc_tensors(" in orch, orch
        else:
            assert "GraphTaskArgs" in orch
            assert orch.count("rt_submit_graph(") == 2, orch


def test_tmr_graph_expansion_preserves_control_flow(tmp_path, monkeypatch):
    @pl.program
    class Loop:
        @pl.function(type=pl.FunctionType.InCore)
        def increment(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            tile = pl.load(c, [0, 0], [16, 16])
            return pl.store(pl.add(tile, 1.0), [0, 0], c)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]], n: pl.Scalar[pl.INDEX]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            with pl.graph("repeat"):
                for i in pl.range(n):
                    if i > 0:
                        c = self.increment(c)
            return c

    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *_args, **_kwargs: _STUB_PTOAS_OUTPUT)
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        ir_compile(Loop, output_dir=str(tmp_path), dump_passes=False)
    source = tmp_path / "orchestration" / "main.cpp"
    orch = source.read_text()
    assert "rt_submit_graph" not in orch
    assert re.search(r"for \(int64_t i\w* = 0; i\w* < n\w*;", orch), orch
    assert re.search(r"if \(\(?0 < i\w*\)", orch), orch
    assert orch.count("rt_submit_aiv_task(") == 1, orch
    _assert_orchestration_compiles(source, runtime_name="tensormap_and_ringbuffer")


@pytest.mark.parametrize(
    "argument, emitted",
    [
        ("0", "0"),
        ("0x8000000000000000", "9223372036854775808ULL"),
        ("0xffffffffffffffff", "18446744073709551615ULL"),
        ("1 << 63", "9223372036854775808ULL"),
        ("bucket=1 << 63", "9223372036854775808ULL"),
        ("bucket=(1 << 64) - 1", "18446744073709551615ULL"),
    ],
)
def test_outer_calendar_hash_uint64_roundtrip(tmp_path, argument, emitted):
    program = pl.parse(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]):
        pl.system.set_outer_calendar_hash({argument})
        with pl.at(level=pl.Level.CORE_GROUP):
            t = pl.load(x, [0, 0], [16, 16])
            pl.store(t, [0, 0], x)
""")
    ir.assert_structural_equal(program, pl.parse(ir.python_print(program, format=False)))
    source = _compile_orch(program, platform="a5")
    assert source.count("rt_set_outer_calendar_hash(") == 1
    assert f"rt_set_outer_calendar_hash(static_cast<uint64_t>({emitted}));" in source
    cpp = tmp_path / "main.cpp"
    cpp.write_text(source)
    _assert_orchestration_compiles(cpp, arch="a5")


@pytest.mark.parametrize("bad", ["True", "0.5", "x", "-1", "0x10000000000000000", "bucket=1 << 64"])
def test_outer_calendar_hash_rejects_invalid_operands(bad):
    with pytest.raises(InvalidOperationError, match="integer scalar|fit uint64"):
        pl.parse(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[4], pl.FP32]):
        pl.system.set_outer_calendar_hash({bad})
""")


@pytest.mark.parametrize("arch", ["a2a3", "a5"])
def test_graph_calendar_hash_all_surfaces_emit_and_compile(tmp_path, monkeypatch, arch):
    """All Graph surfaces honor the target's Calendar submission ABI."""

    @pl.program
    class BucketedGraphs:
        @pl.function(type=pl.FunctionType.InCore)
        def increment(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            t = pl.load(c, [0, 0], [128, 128])
            return pl.store(pl.add(t, 1.0), [0, 0], c)

        @pl.function(type=pl.FunctionType.Graph)
        def layer(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            with pl.at(level=pl.Level.CORE_GROUP):
                t = pl.load(c, [0, 0], [128, 128])
                pl.store(pl.add(t, 1.0), [0, 0], c)
            return c

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]], seq_len: pl.Scalar[pl.INT64]
        ) -> pl.Tensor[[128, 128], pl.FP32]:
            # Keep independent outer and subgraph keys through lowering.
            pl.system.set_outer_calendar_hash(seq_len)
            # Bucket variable is consumed ONLY by calendar_hash — DCE must keep it alive.
            bucket = seq_len // 128
            c = self.layer(c, calendar_hash=bucket)
            with pl.graph("scope_bucket", calendar_hash=0):
                c = self.increment(c)
            with pl.manual_scope():
                c, seed = pl.submit(self.increment, c)
                c, g_done = pl.submit(self.layer, c, deps=[seed], calendar_hash=bucket + 1)
                with pl.graph("scope_submit_bucket", deps=[g_done], calendar_hash=bucket) as done:
                    c, _inner = pl.submit(self.increment, c)
                c, _tail = pl.submit(self.increment, c, deps=[done])
            return c

    # Print -> reparse round-trip preserves calendar_hash on Call, Submit, and GraphScopeStmt.
    printed = BucketedGraphs.as_python()
    assert "calendar_hash=bucket" in printed
    assert "calendar_hash=0" in printed
    assert "calendar_hash=bucket + 1" in printed

    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        ir_compile(
            BucketedGraphs,
            skip_ptoas=False,
            backend_type=BackendType.Ascend910 if arch == "a2a3" else BackendType.Ascend950,
            output_dir=str(tmp_path),
            dump_passes=False,
        )
    source = tmp_path / "orchestration" / "main.cpp"
    _assert_orchestration_compiles(source, arch=arch)
    entry = _entry_body(source.read_text())
    assert entry.count("rt_set_outer_calendar_hash(") == 1
    assert "rt_set_outer_calendar_hash(static_cast<uint64_t>(seq_len));" in entry
    if arch == "a5":
        assert entry.count("simpler::hbg::GraphSubmitOptions{static_cast<uint64_t>(") == 4, entry
    else:
        assert "GraphSubmitOptions" not in entry
    assert "rt_submit_graph(&pypto_graph_layer, " in entry
    assert "rt_submit_graph(&pypto_graph_scope_bucket, " in entry
    assert "rt_submit_graph(&pypto_graph_scope_submit_bucket, " in entry


def test_graph_calendar_hash_inline_helper(tmp_path, monkeypatch):
    @pl.program
    class InlineBuckets:
        @pl.function(type=pl.FunctionType.Inline)
        def bucket(self, n: pl.Scalar[pl.INT64]) -> pl.Scalar[pl.INT64]:
            return n // 128

        @pl.function(type=pl.FunctionType.InCore)
        def inc(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            t = pl.load(c, [0, 0], [128, 128])
            return pl.store(pl.add(t, 1.0), [0, 0], c)

        @pl.function(type=pl.FunctionType.Graph)
        def layer(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
            return self.inc(c)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]], n: pl.Scalar[pl.INT64]
        ) -> pl.Tensor[[128, 128], pl.FP32]:
            with pl.graph("outer", calendar_hash=self.bucket(n)):
                c = self.inc(c)
            if n > 0:
                with pl.graph("conditional", calendar_hash=self.bucket(n)):
                    c = self.inc(c)
            c = self.layer(c, calendar_hash=self.bucket(n))
            with pl.manual_scope():
                c, _done = pl.submit(self.layer, c, calendar_hash=self.bucket(n))
            return c

    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        ir_compile(
            InlineBuckets, backend_type=BackendType.Ascend950, output_dir=str(tmp_path), dump_passes=False
        )
    source = tmp_path / "orchestration" / "main.cpp"
    _assert_orchestration_compiles(source, arch="a5")
    entry = _entry_body(source.read_text())
    dispatches = re.findall(
        r"rt_submit_graph\(&pypto_graph_(\w+), [^;\n]*?"
        r"simpler::hbg::GraphSubmitOptions\{static_cast<uint64_t>\((\w+)\)\}",
        entry,
    )
    assert [name for name, _ in dispatches] == ["outer", "conditional", "layer", "layer"], entry
    bucket_vars = set(re.findall(r"int64_t (\w+) = [^\n]*\}\(n, 128\)[^\n]*;", entry))
    assert all(value in bucket_vars for _, value in dispatches), entry


@pytest.mark.parametrize("operator", ["//", "%"], ids=["floor-div", "floor-mod"])
def test_nested_signed_floor_expressions_keep_generated_cpp_bounded(tmp_path, operator):
    divisors = [f"divisor_{index}" for index in range(7)]
    parameters = ", ".join(f"{name}: pl.Scalar[pl.INT64]" for name in divisors)
    expression = f" {operator} ".join(["n", *divisors])
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def inc(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        tile = pl.load(c, [0, 0], [128, 128])
        return pl.store(pl.add(tile, 1.0), [0, 0], c)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
             n: pl.Scalar[pl.INT64], {parameters}) -> pl.Tensor[[128, 128], pl.FP32]:
        count = {expression}
        with pl.graph("bucket", calendar_hash=count):
            c = self.inc(c)
        return c
""")
    source = _compile_orch(program)
    # Each additional operation contributes a constant amount of emitted C++.
    assert len(source) < 10_000, len(source)
    cpp = tmp_path / "main.cpp"
    cpp.write_text(source)
    _assert_orchestration_compiles(cpp)


def test_graph_calendar_hash_jit_surfaces_compile(tmp_path, monkeypatch):
    """@pl.jit supports calendar_hash on @pl.jit.graph calls, pl.submit, and pl.graph."""

    @pl.jit.incore
    def inc(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        t = pl.load(c, [0, 0], [128, 128])
        return pl.store(pl.add(t, 1.0), [0, 0], c)

    @pl.jit.graph
    def graph_layer(c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]]) -> pl.Tensor[[128, 128], pl.FP32]:
        return inc(c)

    @pl.jit
    def entry(
        c: pl.InOut[pl.Tensor[[128, 128], pl.FP32]], seq_len: pl.Scalar[pl.INT64]
    ) -> pl.Tensor[[128, 128], pl.FP32]:
        bucket = seq_len // 128
        c = graph_layer(c, calendar_hash=bucket)
        with pl.graph("inline_bucket", calendar_hash=bucket + 1):
            c = inc(c)
        with pl.manual_scope():
            c, seed = pl.submit(inc, c)
            c, _done = pl.submit(graph_layer, c, deps=[seed], calendar_hash=0)
        return c

    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT)
    x = torch.zeros((128, 128), dtype=torch.float32)
    cfg = RunConfig(
        arch=BackendType.Ascend950,
        save_kernels=True,
        save_kernels_dir=str(tmp_path),
        dump_passes=False,
    )
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        compiled = entry.compile(x, 256, config=cfg)
    source = Path(compiled.output_dir) / "orchestration" / "entry.cpp"
    _assert_orchestration_compiles(source, arch="a5")
    body = _entry_body(source.read_text())
    # Subgraph buckets alone must never synthesize a missing outer declaration.
    assert "rt_set_outer_calendar_hash" not in body
    assert body.count("simpler::hbg::GraphSubmitOptions{static_cast<uint64_t>(") == 3, body


def test_graph_calendar_hash_tmr_drops_hint_and_inlines(tmp_path, monkeypatch):
    """TMR drops calendar_hash cleanly when expanding pl.graph and Graph calls."""

    @pl.program
    class PortableBucketed:
        @pl.function(type=pl.FunctionType.InCore)
        def inc(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            return pl.store(pl.add(pl.load(c, [0, 0], [16, 16]), 1.0), [0, 0], c)

        @pl.function(type=pl.FunctionType.Graph)
        def layer(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            return self.inc(c)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]], bucket: pl.Scalar[pl.INT64]
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            c = self.layer(c, calendar_hash=bucket)
            with pl.graph("region", calendar_hash=0):
                c = self.inc(c)
            return c

    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT)
    with passes.PassContext([], runtime=passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER):
        ir_compile(PortableBucketed, output_dir=str(tmp_path), dump_passes=False)
    source = tmp_path / "orchestration" / "main.cpp"
    orch = source.read_text()
    assert "rt_submit_graph" not in orch
    assert "GraphSubmitOptions" not in orch
    assert orch.count("rt_submit_aiv_task(") == 2, orch
    _assert_orchestration_compiles(source, runtime_name="tensormap_and_ringbuffer")


def test_calendar_hash_rejected_on_non_graph_calls():
    """Parser rejects calendar_hash on non-Graph calls, submits, and spmd_submit."""

    with pytest.raises(ParserTypeError, match=r"does not accept keyword argument 'calendar_hash'"):

        @pl.program
        class BadDirect:
            @pl.function(type=pl.FunctionType.InCore)
            def inc(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
                return pl.store(pl.add(pl.load(c, [0, 0], [16, 16]), 1.0), [0, 0], c)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
                return self.inc(c, calendar_hash=0)

    with pytest.raises(ParserTypeError, match=r"does not accept keyword argument 'calendar_hash'"):

        @pl.program
        class BadSubmit:
            @pl.function(type=pl.FunctionType.InCore)
            def inc(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
                return pl.store(pl.add(pl.load(c, [0, 0], [16, 16]), 1.0), [0, 0], c)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
                with pl.manual_scope():
                    c, _tid = pl.submit(self.inc, c, calendar_hash=0)
                return c

    with pytest.raises(ParserTypeError, match=r"does not accept keyword argument 'calendar_hash'"):

        @pl.program
        class BadSpmdSubmit:
            @pl.function(type=pl.FunctionType.Graph)
            def layer(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
                with pl.at(level=pl.Level.CORE_GROUP):
                    pl.store(pl.add(pl.load(c, [0, 0], [16, 16]), 1.0), [0, 0], c)
                return c

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, c: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
                with pl.manual_scope():
                    c, _tid = pl.spmd_submit(self.layer, c, core_num=2, calendar_hash=0)
                return c


@pytest.mark.parametrize("prestage", [False, True])
def test_graph_auto_config_hoists_runtime_alloc_and_keys_structural_scalars(tmp_path, prestage):
    """Runtime create_tensor hoists to caller; IfStmt and core_num auto-key GraphConfig.

    A pure kernel-forwarded scalar (`num_tokens`) must stay out of GraphConfig while
    structural scalars (`balanced`, `workers`) populate `Config::scalar_*` and the
    hoisted workspace tensor's runtime extent (`slots`) is keyed via `Config::boundary`.
    """

    @pl.program
    class AutoConfigGraph:
        @pl.function(type=pl.FunctionType.AIV)
        def work(
            self,
            ws: pl.InOut[pl.Tensor[[pl.dynamic("SLOTS"), 16], pl.FP32]],
            out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            num_tokens: pl.Scalar[pl.INT32],
        ) -> tuple[pl.Tensor[[pl.dynamic("SLOTS"), 16], pl.FP32], pl.Tensor[[16, 16], pl.FP32]]:
            t: pl.Tile[[16, 16], pl.FP32] = pl.load(out, [0, 0], [16, 16])
            t = pl.add(t, pl.cast(num_tokens, pl.FP32))
            out = pl.store(t, [0, 0], out)
            return ws, out

        @pl.function(type=pl.FunctionType.Graph)
        def layer(
            self,
            out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            num_tokens: pl.Scalar[pl.INT32],
            balanced: pl.Scalar[pl.BOOL],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            slots = pl.max(pl.cast(num_tokens, pl.INDEX), 1) * 2
            ws = pl.create_tensor([slots, 16], pl.FP32)
            workers = pl.max(
                pl.min(pl.cast(num_tokens, pl.INDEX), pl.cast(pl.system.available_cluster_count(), pl.INDEX)),
                1,
            )
            if balanced:
                with pl.manual_scope():
                    (ws, out), _t0 = pl.spmd_submit(self.work, ws, out, num_tokens, core_num=workers)
            else:
                with pl.manual_scope():
                    (ws, out), _t1 = pl.spmd_submit(self.work, ws, out, num_tokens, core_num=1)
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            out: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            num_tokens: pl.Scalar[pl.INT32],
            balanced: pl.Scalar[pl.BOOL],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            self.layer(out, num_tokens, balanced)
            return out

    if prestage:
        text = python_print(AutoConfigGraph, format=False)
        invocation = "self.layer(out, num_tokens, balanced)"
        assert text.count(invocation) == 1, text
        text = text.replace(
            invocation, 'self.layer(out, num_tokens, balanced, attrs={"prestage_roots": True})'
        )
        AutoConfigGraph = pl.parse_program(text)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        ir_compile(
            AutoConfigGraph,
            backend_type=backend.BackendType.Ascend950,
            skip_ptoas=True,
            output_dir=str(tmp_path),
            dump_passes=False,
        )
    source = next(tmp_path.rglob("orchestration/*.cpp"))
    orch = source.read_text()
    # Hoisted workspace creation runs in the caller (`main`), not inside the Graph body.
    graph_def_pos = orch.index("static void pypto_graph_layer(")
    main_def_pos = orch.index("aicpu_orchestration_entry(")
    graph_body = orch[graph_def_pos:main_def_pos]
    main_body = orch[main_def_pos:]
    assert "alloc_tensors(" not in graph_body, graph_body
    assert "alloc_tensors(" in main_body, main_body
    assert "pypto_graph_boundary_layout(" in main_body, main_body
    # Structural scalars (`balanced` and hoisted `workers`) are keyed in Config.
    assert "struct pypto_graph_layerConfig : simpler::hbg::ConfigBase" in orch, orch
    assert "_pypto_graph_config.scalar_" in graph_body, graph_body
    # Pure kernel-forwarded `num_tokens` (scalar slot 0) must stay out of Config.
    assert "scalar_0" not in orch, orch
    assert (".set_prestage_roots(true);" in main_body) is prestage
    _assert_orchestration_compiles(source, runtime_name="host_build_graph", arch="a5")


@pytest.mark.parametrize(
    "runtime", [passes.RuntimeKind.HOST_BUILD_GRAPH, passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER]
)
@pytest.mark.parametrize("arch", ["a2a3", "a5"])
def test_graph_prestage_roots_full_compile(tmp_path, monkeypatch, runtime, arch):
    @pl.program
    class PrestageRoots:
        @pl.function(type=pl.FunctionType.InCore)
        def inc(self, x: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            return pl.store(pl.add(pl.load(x, [0, 0], [16, 16]), 1.0), [0, 0], x)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            with pl.graph("first", prestage_roots=True):
                x = self.inc(x)
            with pl.graph("second", prestage_roots=True):
                x = self.inc(x)
            return x

    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT)
    with passes.PassContext([], runtime=runtime):
        ir_compile(
            PrestageRoots,
            output_dir=str(tmp_path),
            dump_passes=False,
            backend_type=BackendType.Ascend910 if arch == "a2a3" else BackendType.Ascend950,
        )
    source = tmp_path / "orchestration" / "main.cpp"
    entry = _entry_body(source.read_text())
    expected = 2 if runtime == passes.RuntimeKind.HOST_BUILD_GRAPH else 0
    assert entry.count(".set_prestage_roots(true);") == expected
    assert ("rt_submit_graph" in entry) is (expected > 0)
    _assert_orchestration_compiles(source, runtime_name=passes.runtime_kind_to_name(runtime), arch=arch)


def test_graph_prestage_roots_preserves_manual_completion_dependencies(tmp_path, monkeypatch):
    @pl.program
    class ManualPrestage:
        @pl.function(type=pl.FunctionType.InCore)
        def inc(self, x: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            return pl.store(pl.add(pl.load(x, [0, 0], [16, 16]), 1.0), [0, 0], x)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(self, x: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:
            with pl.manual_scope():
                x, seed = pl.submit(self.inc, x)
                with pl.graph("layer", deps=[seed], prestage_roots=True) as done:
                    x, _inner = pl.submit(self.inc, x)
                x, _tail = pl.submit(self.inc, x, deps=[done])
            return x

    monkeypatch.setattr(pto_backend, "_compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT)
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH):
        ir_compile(ManualPrestage, output_dir=str(tmp_path), dump_passes=False)
    source = tmp_path / "orchestration" / "main.cpp"
    text = _entry_body(source.read_text())
    assert text.count(".set_prestage_roots(true);") == 1
    assert ".set_dependencies(" in text
    _assert_orchestration_compiles(source)


@pytest.mark.parametrize("kind", ["Spmd", "Group"])
@pytest.mark.parametrize(
    "hint, value", [("calendar_hash", "pl.const(0, pl.INT64)"), ("prestage_roots", "True")]
)
def test_direct_codegen_rejects_graph_hints_before_wrapper_dispatch(kind, hint, value):
    # These IR calls deliberately bypass GraphBoundaryLegalized, as direct
    # codegen clients can. Ownership must be checked before wrapper routing.
    source = (
        "@pl.program\nclass P:\n"
        f"    @pl.function(type=pl.FunctionType.{kind})\n"
        "    def wrapper(self, x: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:\n"
        "        return x\n"
        "    @pl.function(type=pl.FunctionType.Orchestration)\n"
        "    def main(self, x: pl.InOut[pl.Tensor[[16, 16], pl.FP32]]) -> pl.Tensor[[16, 16], pl.FP32]:\n"
        f'        x = self.wrapper(x, attrs={{"{hint}": {value}}})\n'
        "        return x\n"
    )
    with (
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
        pytest.raises(ValueError, match=rf"{hint} is only valid on FunctionType.Graph"),
    ):
        _generate_orch_code(pl.parse_program(source))


@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_hoisted_writeback_omits_unobserved_parent_from_graph_task_args(dynamic):
    """A varying offset between bank and view would split the Graph replay key."""
    rows = pl.dynamic("rows") if dynamic else 512

    @pl.program
    class PerLayerWrite:
        @pl.function(type=pl.FunctionType.InCore)
        def copy(
            self, x: pl.Tensor[[128, 128], pl.FP32], dst: pl.Out[pl.Tensor[[128, 128], pl.FP32]]
        ) -> pl.Tensor[[128, 128], pl.FP32]:
            tile = pl.load(x, [0, 0], [128, 128])
            pl.store(tile, [0, 0], dst)
            return dst

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[128, 128], pl.FP32],
            bank: pl.InOut[pl.Tensor[[rows, 128], pl.FP32]],
            out: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        ) -> tuple[pl.Tensor[[rows, 128], pl.FP32], pl.Tensor[[128, 128], pl.FP32]]:
            for i in pl.range(4):
                with pl.graph("layer"):
                    view = pl.slice(bank, [128, 128], [i * 128, 0])
                    _written = self.copy(x, view)
                    out = self.copy(x, out)
            return bank, out

    entry = _entry_body(_compile_orch(PerLayerWrite, platform="a5"))
    view = re.search(r"Tensor (\w+) = ext_bank\.view\(", entry)
    assert view is not None, entry
    assert re.findall(r"\.add_(input|output|inout)\((\w+)\)", entry) == [
        ("input", "ext_x"),
        ("inout", view.group(1)),
        ("inout", "ext_out"),
    ]


def test_hoisted_per_layer_slice_omits_dead_parent_from_graph_task_args(tmp_path):
    """A per-layer slice hoisted out of a Graph must not leave its dead parent in GraphTaskArgs.

    Leaving the parent weight bank on the boundary alongside the per-layer slice
    records a different relative alias offset per iteration in
    `pypto_graph_boundary_layout`, splitting cache keys and overflowing
    `GRAPH_MAX_DEFINITIONS` across layers.
    """

    @pl.program
    class PerLayerWeightSlice:
        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            weights: pl.Tensor[[4, 128, 128], pl.FP32],
            out: pl.InOut[pl.Tensor[[128, 128], pl.FP32]],
        ) -> pl.Tensor[[128, 128], pl.FP32]:
            for layer in pl.range(4):
                with pl.graph("layer"):
                    layer_w: pl.Tensor[[128, 128], pl.FP32] = weights[layer]
                    with pl.at(level=pl.Level.CORE_GROUP):
                        t: pl.Tile[[128, 128], pl.FP32] = pl.load(layer_w, [0, 0], [128, 128])
                        pl.store(t, [0, 0], out)
            return out

    with (
        mock.patch("pypto.backend.pto_backend._compile_pto_module", lambda *_a, **_kw: _STUB_PTOAS_OUTPUT),
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
    ):
        ir_compile(
            PerLayerWeightSlice,
            skip_ptoas=False,
            backend_type=BackendType.Ascend950,
            output_dir=str(tmp_path),
            dump_passes=False,
        )

    orch = (tmp_path / "orchestration/main.cpp").read_text()
    entry = _entry_body(orch)
    body = _graph_body(orch)
    # The parent `ext_weights` must be sliced at the call site and omitted from GraphTaskArgs.
    assert "add_input(ext_weights)" not in entry, entry
    tensor_params = re.findall(r"const Tensor& (\w+) = args\.tensor\(\d+\)\.ref\(\);", body)
    assert len(tensor_params) == 2, tensor_params
    for pname in tensor_params:
        assert len(re.findall(rf"\b{re.escape(pname)}\b", body)) > 1, (pname, body)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
