# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Synchronization policy, cache isolation and persisted PTO replay contracts."""

import json
import os
import re
import subprocess
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType, pto_backend
from pypto.backend._sync_strategy import read_sync_metadata, write_sync_metadata
from pypto.compile_profiling import StageRecord
from pypto.ir.compile import _run_pass_pipeline
from pypto.jit.cache import make_cache_key
from pypto.jit.decorator import _resolve_compile_request, _resolve_sync_strategy
from pypto.language.diagnostics import ParserSyntaxError
from pypto.runtime import CompileOptions, ExecutionMode, RunConfig
from pypto.runtime.debug import pto_rebuild


@pl.program
class VectorCopy:
    @pl.function
    def main(
        self, a: pl.Tensor[[32, 32], pl.FP32], b: pl.Out[pl.Tensor[[32, 32], pl.FP32]]
    ) -> pl.Tensor[[32, 32], pl.FP32]:
        with pl.at(level=pl.Level.CORE_GROUP):
            x = pl.load(a, [0, 0], [32, 32])
            y = pl.add(x, 1.0)
            pl.store(y, [0, 0], b)
        return b


@pl.program
class PerUnitSync:
    @pl.function(type=pl.FunctionType.InCore)
    def project(
        self, x: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]
    ) -> pl.Tensor[[32, 32], pl.FP32]:
        pl.func_attr({"sync_strategy": passes.AutoSyncStrategy.EVENT})
        tile = pl.load(x, [0, 0], [32, 32])
        return pl.store(pl.add(tile, 1.0), [0, 0], out)

    @pl.function
    def main(
        self, x: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]
    ) -> pl.Tensor[[32, 32], pl.FP32]:
        projected = self.project(x, out)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="neighbor"):
            tile = pl.load(projected, [0, 0], [32, 32])
            updated = pl.store(pl.add(tile, 2.0), [0, 0], projected)
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="finish", sync_strategy=pl.AutoSyncStrategy.BUFID):
            tile = pl.load(updated, [0, 0], [32, 32])
            result = pl.store(pl.add(tile, 3.0), [0, 0], updated)
        return result


def test_unit_declarations_round_trip():
    printed = ir.python_print(PerUnitSync)
    assert "pl.AutoSyncStrategy.EVENT" in printed
    assert "sync_strategy=pl.AutoSyncStrategy.BUFID" in printed
    ir.assert_structural_equal(PerUnitSync, pl.parse_program(printed))


def test_none_inherits_and_invalid_placements_fail():
    printed = ir.python_print(PerUnitSync, format=False)
    inherited = pl.parse_program(
        printed.replace("pl.AutoSyncStrategy.EVENT", "None").replace("pl.AutoSyncStrategy.BUFID", "None")
    )
    assert "sync_strategy" not in ir.python_print(inherited)
    with pytest.raises(ParserSyntaxError, match="AutoSyncStrategy"):
        pl.parse_program(printed.replace("pl.AutoSyncStrategy.BUFID", "True"))
    with pytest.raises(ParserSyntaxError, match="requires level=pl.Level.CORE_GROUP"):
        pl.parse_program(
            printed.replace(
                "with pl.at(level=pl.Level.CORE_GROUP, sync_strategy",
                "with pl.at(level=pl.Level.CHIP, sync_strategy",
            )
        )


@pytest.mark.parametrize("kind", ["InCore", "AIC", "AIV", "Group", "Spmd"])
def test_scope_override_inside_device_function_is_rejected(kind):
    with pytest.raises(ParserSyntaxError, match="must define a kernel from orchestration"):
        pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.{kind})
    def kernel(self, x: pl.Tensor[[32, 32], pl.FP32]):
        with pl.at(level=pl.Level.CORE_GROUP, sync_strategy=pl.AutoSyncStrategy.EVENT):
            pl.store(pl.load(x, [0, 0], [32, 32]), [0, 0], x)
""")


@pytest.mark.parametrize("caller", ["InCore", "Orchestration"])
def test_inline_scope_override_uses_call_site_placement(tmp_path, caller):
    program = pl.parse_program(f"""
@pl.program
class P:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(self, x: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="copy", sync_strategy=pl.AutoSyncStrategy.BUFID):
            pl.store(pl.load(x, [0, 0], [32, 32]), [0, 0], out)

    @pl.function(type=pl.FunctionType.{caller})
    def main(self, x: pl.Tensor[[32, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        self.helper(x, out)
""")
    error = pytest.raises(ValueError, match="Set sync_strategy on the enclosing kernel with pl.func_attr")
    # The round-trip instrument reparses the inlined DSL before the outlining pass runs.
    with passes.PassContext([]), error if caller == "InCore" else nullcontext():
        ir.compile(program, backend_type=BackendType.Ascend950, output_dir=str(tmp_path), skip_ptoas=True)
    if caller == "Orchestration":
        assert "// pypto.ptoas_buffer_id_sync" in (tmp_path / "kernels/aiv/copy.pto").read_text()


def test_local_bufid_rejects_a3_raw_emission(tmp_path):
    with pytest.raises(RuntimeError, match="sync_strategy=BUFID requires Ascend950"):
        ir.compile(
            PerUnitSync,
            backend_type=BackendType.Ascend910,
            output_dir=str(tmp_path),
            dump_passes=False,
            skip_ptoas=True,
        )


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("default", [passes.AutoSyncStrategy.EVENT, passes.AutoSyncStrategy.BUFID])
def test_compile_and_replay_select_one_strategy_per_unit(tmp_path, monkeypatch, default):
    binary = pto_backend._find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is required to verify per-unit compilation and replay")
    event, bufid = "--enable-insert-sync", "--enable-bufid_sync"
    expected = {
        "project": [event],
        "neighbor": [bufid if default == passes.AutoSyncStrategy.BUFID else event],
        "finish": [bufid],
    }
    commands = {}
    run = subprocess.run

    def record(cmd, *args, **kwargs):
        if cmd[0] == binary and "-o" in cmd and str(cmd[1]).endswith(".pto"):
            commands[Path(cmd[1]).stem] = [flag for flag in cmd if flag in (event, bufid)]
        return run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", record)
    with passes.PassContext([], sync_strategy=default):
        ir.compile(
            PerUnitSync, backend_type=BackendType.Ascend950, output_dir=str(tmp_path), dump_passes=False
        )
    assert commands == expected
    for pto in (tmp_path / "ptoas").glob("*.pto"):
        strategy = "bufid" if expected[pto.stem] == [bufid] else "event"
        assert json.loads(pto.with_suffix(".json").read_text())["sync_strategy"] == strategy
        # Rebuild the edited modules outside their original compilation context.
        with pto.open("a") as f:
            f.write("\n// Replay this unit.\n")
        os.utime(pto.with_suffix(".cpp"), (1, 1))
    commands.clear()
    assert {Path(path).stem for path in pto_rebuild.rebuild_kernel_cpp_from_pto(tmp_path)} == expected.keys()
    assert commands == expected


@pytest.mark.parametrize("strategy", list(passes.AutoSyncStrategy.__members__.values()))
@pytest.mark.parametrize("planner", list(passes.MemoryPlanner.__members__.values()))
def test_flags_replace_event_and_preserve_level(monkeypatch, strategy, planner):
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a5"])
    flags = pto_backend._get_ptoas_flags(planner, sync_strategy=strategy)
    expected = "--enable-bufid_sync" if strategy == passes.AutoSyncStrategy.BUFID else "--enable-insert-sync"
    level = "level2" if planner == passes.MemoryPlanner.PTOAS else "level3"
    assert flags == [expected, f"--pto-level={level}", "--pto-arch", "a5"]


def test_default_flags_remain_event(monkeypatch):
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a3"])
    assert pto_backend._get_ptoas_flags() == [
        "--enable-insert-sync",
        "--pto-level=level3",
        "--pto-arch",
        "a3",
    ]


@pytest.mark.parametrize(
    "extra", ["--enable-insert-sync", "--enable-unified-sync", "--enable-bufid_sync=false"]
)
def test_target_flags_cannot_add_competing_sync_flags(monkeypatch, extra):
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a5", extra])
    with pytest.raises(ValueError, match="mutually exclusive"):
        pto_backend._get_ptoas_flags(sync_strategy=passes.AutoSyncStrategy.BUFID)


@pytest.mark.parametrize("invalid", ["bufid", "unified", "typo", 1, None])
def test_invalid_strategy_rejected(monkeypatch, invalid):
    with pytest.raises(ValueError, match="sync_strategy must be AutoSyncStrategy"):
        pto_backend._get_ptoas_flags(sync_strategy=invalid)


def test_context_round_trip_and_cache_resolution():
    assert passes.PassContext([]).get_sync_strategy() == passes.AutoSyncStrategy.EVENT
    with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.BUFID):
        assert _resolve_sync_strategy() == passes.AutoSyncStrategy.BUFID
        with passes.PassContext([]):
            assert _resolve_sync_strategy() == passes.AutoSyncStrategy.EVENT
        assert _resolve_sync_strategy() == passes.AutoSyncStrategy.BUFID


def test_sync_option_preserves_existing_context_options():
    # Appending sync selection must preserve the mainline software-pipeline
    # and hardware-loop reporting arguments in the C++/Python constructor ABI.
    ctx = passes.PassContext(
        [],
        enable_buffer_ir=False,
        enable_software_pipeline=True,
        report_hardware_loops=True,
        sync_strategy=passes.AutoSyncStrategy.BUFID,
    )
    assert ctx.get_enable_software_pipeline()
    assert ctx.get_report_hardware_loops()
    assert ctx.get_sync_strategy() == passes.AutoSyncStrategy.BUFID


@pytest.mark.parametrize("options", [CompileOptions, RunConfig])
def test_compile_options_forward_only_explicit_strategy(options):
    default = options()
    kwargs = default.as_compile_kwargs() if isinstance(default, CompileOptions) else default.compile_kwargs()
    assert "sync_strategy" not in kwargs
    configured = options(sync_strategy=passes.AutoSyncStrategy.BUFID)
    kwargs = (
        configured.as_compile_kwargs()
        if isinstance(configured, CompileOptions)
        else configured.compile_kwargs()
    )
    assert kwargs["sync_strategy"] == passes.AutoSyncStrategy.BUFID


def test_jit_rejects_explicit_context_conflict_before_cache_lookup():
    with pytest.raises(RuntimeError, match="sync_strategy while a PassContext is already active"):
        _resolve_compile_request(RunConfig(sync_strategy=passes.AutoSyncStrategy.BUFID))


@pytest.mark.parametrize("via_config", [False, True])
def test_jit_cache_does_not_reuse_other_policy(monkeypatch, via_config):
    # An explicit artifact directory requests rebuilding instead of cache reuse.
    monkeypatch.delenv("PYPTO_PROG_BUILD_DIR", raising=False)

    @pl.jit
    def kernel(x: pl.Tensor[[32], pl.FP32]):
        with pl.at(level=pl.Level.CORE_GROUP):
            y = pl.add(x, 1.0)
        return y

    builds = []

    def compile_kernel(*args, **kwargs):
        result = object()
        builds.append(result)
        return result

    monkeypatch.setattr(kernel, "_compile", compile_kernel)
    config = RunConfig(backend_type=BackendType.Ascend950, dump_passes=False)
    with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.EVENT):
        event = kernel.compile(config=config)
        assert kernel.compile(config=config) is event
    if via_config:
        # The unit-test harness supplies a context; test the explicit field's
        # key resolution separately from that harness with a default-free scope.
        monkeypatch.setattr(passes.PassContext, "current", lambda: None)
        bufid = kernel.compile(
            config=RunConfig(
                backend_type=BackendType.Ascend950,
                sync_strategy=passes.AutoSyncStrategy.BUFID,
                dump_passes=False,
            )
        )
    else:
        with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.BUFID):
            bufid = kernel.compile(config=config)
            assert kernel.compile(config=config) is bufid
    assert bufid is not event
    assert len(builds) == 2


def test_policy_splits_cache_identity():
    args: dict[str, Any] = dict(
        source_hash="source", param_names=[], tensor_shapes={}, tensor_dtypes={}, dynamic_dims=set()
    )
    event = make_cache_key(**args)
    bufid = make_cache_key(**args, sync_strategy=passes.AutoSyncStrategy.BUFID)
    assert event != bufid
    assert dict(event.compile_opts or ())["sync_strategy"] == "event"
    assert dict(bufid.compile_opts or ())["sync_strategy"] == "bufid"


def test_bufid_rejected_on_a2a3(tmp_path):
    with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.BUFID):
        with pytest.raises(ValueError, match="BUFID requires Ascend950"):
            ir.compile(
                VectorCopy, backend_type=BackendType.Ascend910, skip_ptoas=True, output_dir=str(tmp_path)
            )


@pytest.mark.parametrize("strategy", list(passes.AutoSyncStrategy.__members__.values()))
def test_explicit_compile_option_without_an_active_context(tmp_path, monkeypatch, strategy):
    # Hide the harness's implicit context to exercise the public keyword path.
    monkeypatch.setattr(passes.PassContext, "current", lambda: None)
    seen = []

    def run(pto_path, output_path, ptoas_flags):
        seen.append(ptoas_flags)
        Path(output_path).write_text("// generated")

    monkeypatch.setattr(pto_backend, "_run_ptoas", run)
    ir.compile(
        VectorCopy,
        backend_type=BackendType.Ascend950,
        output_dir=str(tmp_path),
        sync_strategy=strategy,
        dump_passes=False,
    )
    expected = "--enable-bufid_sync" if strategy == passes.AutoSyncStrategy.BUFID else "--enable-insert-sync"
    assert seen and all(flags[0] == expected for flags in seen)


@pytest.mark.parametrize("dump,profiling", [(False, False), (True, False), (False, True), (True, True)])
def test_compile_carries_policy_through_nested_contexts_and_replay(tmp_path, monkeypatch, dump, profiling):
    commands = []
    observed = []

    def observe(_pass, _program):
        ctx = passes.PassContext.current()
        assert ctx is not None
        observed.append(ctx.get_sync_strategy())

    def run_ptoas(pto_path, cpp_path, ptoas_flags):
        commands.append(ptoas_flags)
        Path(cpp_path).write_text("// generated kernel")

    monkeypatch.setattr(pto_backend, "_run_ptoas", run_ptoas)
    instrument = passes.CallbackInstrument(before_pass=observe)
    with passes.PassContext([instrument], sync_strategy=passes.AutoSyncStrategy.BUFID):
        ir.compile(
            VectorCopy,
            backend_type=BackendType.Ascend950,
            output_dir=str(tmp_path),
            dump_passes=dump,
            profiling=profiling,
        )
    assert observed and set(observed) == {passes.AutoSyncStrategy.BUFID}
    assert commands and all(flags[0] == "--enable-bufid_sync" for flags in commands)
    for pto_path in (tmp_path / "ptoas").glob("*.pto"):
        flags = read_sync_metadata(pto_path, ["--enable-insert-sync"])
        assert flags == commands[0]
        assert json.loads(pto_path.with_suffix(".json").read_text())["sync_strategy"] == "bufid"


def test_direct_backend_codegen_inherits_context_policy(tmp_path, monkeypatch):
    seen = []

    def run(pto_path, output_path, ptoas_flags):
        seen.append(ptoas_flags)
        Path(output_path).write_text("// generated")

    monkeypatch.setattr(pto_backend, "_run_ptoas", run)
    with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.BUFID):
        pipeline = _run_pass_pipeline(VectorCopy, operation="compile", backend_type=BackendType.Ascend950)
        pto_backend.generate(pipeline.transformed_program, str(tmp_path))
    assert seen and all(flags[0] == "--enable-bufid_sync" for flags in seen)


@pytest.mark.parametrize("strategy", list(passes.AutoSyncStrategy.__members__.values()))
def test_a5_policy_with_real_ptoas(tmp_path, strategy):
    """Exercise DSL lowering, PTO emission and the real compiler when available."""
    if pto_backend._find_ptoas_binary() is None:
        pytest.skip("PTOAS is not installed")
    with passes.PassContext([], sync_strategy=strategy):
        ir.compile(
            VectorCopy,
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            output_dir=str(tmp_path),
            dump_passes=False,
        )
    pto_paths = list((tmp_path / "ptoas").glob("*.pto"))
    assert pto_paths
    original_cpp = {}
    for pto_path in pto_paths:
        cpp = pto_path.with_suffix(".cpp")
        original_cpp[cpp] = cpp.read_bytes()
        assert original_cpp[cpp]
        os.utime(cpp, (1, 1))
        metadata = json.loads(pto_path.with_suffix(".json").read_text())
        assert metadata["sync_strategy"] == strategy.name.lower()

    # Force a real rebuild through the public splicing entry point. The process
    # is outside the compilation context, so it must recover the original policy.
    assert pto_rebuild.rebuild_kernel_cpp_from_pto(tmp_path)
    for cpp, before in original_cpp.items():
        assert cpp.read_bytes() == before


@pytest.mark.parametrize("dynamic", [False, True])
def test_bufid_policy_preserves_manual_aic_handoff(tmp_path, dynamic):
    if pto_backend._find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")

    @pl.program
    class ManualHandoff:
        @pl.function(type=pl.FunctionType.AIC)
        def kernel(
            self,
            weights: pl.Tensor[[32, 32], pl.FP16],
            out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            slot: pl.Scalar[pl.INDEX],
        ):
            tile = pl.tile.load(weights, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.MTE1, 0)
            lhs = pl.tile.move(tile, target_memory=pl.Mem.Left)
            rhs = pl.tile.move(tile, target_memory=pl.Mem.Right)
            pl.system.set_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
            pl.system.wait_flag(pl.PipeType.MTE1, pl.PipeType.M, 0)
            if dynamic:
                token = slot
            else:
                token = 14
            pl.system.get_buf(token, pipe=pl.PipeType.M)
            product = pl.tile.matmul(lhs, rhs)
            pl.system.rls_buf(token, pipe=pl.PipeType.M)
            pl.system.get_buf(token, pipe=pl.PipeType.FIX)
            pl.tile.store(product, [0, 0], out)
            pl.system.rls_buf(token, pipe=pl.PipeType.FIX)

    # A dynamic ID may have the same runtime value as the allocator's ID 0.
    # The compiler must emit exactly the author's two handoffs in either case.
    with passes.PassContext([], sync_strategy=passes.AutoSyncStrategy.BUFID):
        ir.compile(
            ManualHandoff, backend_type=BackendType.Ascend950, dump_passes=False, output_dir=str(tmp_path)
        )
    (compiled_unit,) = (tmp_path / "ptoas").glob("*.cpp")
    cpp = compiled_unit.read_text()
    calls = re.findall(r"(get_buf|rls_buf)\((PIPE_\w+), (\w+), 0\)", cpp)
    assert [(op, pipe) for op, pipe, _ in calls] == [
        ("get_buf", "PIPE_M"),
        ("rls_buf", "PIPE_M"),
        ("get_buf", "PIPE_FIX"),
        ("rls_buf", "PIPE_FIX"),
    ]
    assert len({token for _, _, token in calls}) == 1
    if dynamic:
        assert not calls[0][2].isdigit()
    else:
        assert calls[0][2] == "14"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("grouped", [False, True])
def test_grouped_and_single_unit_persist_the_same_policy(tmp_path, monkeypatch, ascend_backend, grouped):
    monkeypatch.setattr(pto_backend, "_generate_kernel_wrapper", lambda *args, **kwargs: "wrapped")
    monkeypatch.setattr(pto_backend, "_get_kernel_output_path", lambda f, *_: f"kernels/{f.name}.cpp")
    monkeypatch.setattr(pto_backend, "_uses_spmd_block_ops", lambda _: False)
    seen = []

    def run(pto_path, output_path, ptoas_flags):
        seen.append(ptoas_flags)
        Path(output_path).write_text("generated")

    monkeypatch.setattr(pto_backend, "_run_ptoas", run)
    files = {}
    span = ir.Span.unknown()
    funcs = [ir.Function(name, [], [], ir.SeqStmts([], span), span) for name in ("first", "second")]
    if grouped:
        pto_backend._emit_group_output(
            files,
            pto_backend._CodegenUnit("group", "module {}", funcs, True, StageRecord(name="test", start=0)),
            "module {}",
            str(tmp_path),
            False,
            sync_strategy=passes.AutoSyncStrategy.BUFID,
        )
        unit = "group"
    else:
        pto_backend._emit_single_function_output(
            files,
            funcs[0],
            "module {}",
            str(tmp_path),
            False,
            sync_strategy=passes.AutoSyncStrategy.BUFID,
        )
        unit = "first"
    assert seen == [["--enable-bufid_sync", "--pto-level=level3", "--pto-arch", "a5"]]
    assert read_sync_metadata(tmp_path / "ptoas" / f"{unit}.pto", []) == seen[0]


@pytest.mark.parametrize("workers", [1, 2])
def test_parallel_ptoas_workers_receive_policy_without_context(tmp_path, monkeypatch, workers):
    seen = []
    monkeypatch.setattr(pto_backend, "_get_max_workers", lambda: workers)

    def emit(unit, output_dir, skip, memory_planner, dump_ptoas_passes, sync_strategy):
        seen.append(sync_strategy)
        return pto_backend._EmitResult(
            name=unit.name, files={}, ptoas_record=StageRecord(name="ptoas", start=0.0, end=1.0)
        )

    monkeypatch.setattr(pto_backend, "_emit_unit", emit)
    units: Any = [
        SimpleNamespace(name=name, stage_record=StageRecord(name=name, start=0.0)) for name in ["a", "b"]
    ]
    pto_backend._run_ptoas_phase(
        units, str(tmp_path), False, None, {}, [], sync_strategy=passes.AutoSyncStrategy.BUFID
    )
    assert seen == [passes.AutoSyncStrategy.BUFID, passes.AutoSyncStrategy.BUFID]


@pytest.mark.parametrize("layout", ["", "next_levels/rank0"])
def test_replay_runs_with_persisted_flags(tmp_path, monkeypatch, layout):
    pto_path = tmp_path / layout / "ptoas" / "unit.pto"
    pto_path.parent.mkdir(parents=True)
    pto_path.write_text("module {}")
    flags = ["--enable-bufid_sync", "--pto-level=level3", "--pto-arch", "a5"]
    write_sync_metadata(pto_path, passes.AutoSyncStrategy.BUFID, flags)
    captured = []
    monkeypatch.setattr(pto_rebuild, "_check_ptoas_version", lambda _: None)

    def run(cmd, **kwargs):
        captured.append(cmd)
        assert kwargs["timeout"] == 60
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pto_rebuild.subprocess, "run", run)
    pto_rebuild._run_ptoas("ptoas", pto_path, pto_path.with_suffix(".cpp"))
    assert captured == [["ptoas", str(pto_path), "-o", str(pto_path.with_suffix(".cpp")), *flags]]


@pytest.mark.parametrize("corrupt", [False, True])
def test_metadata_is_validated_and_invalidates_replay_stamp(tmp_path, monkeypatch, corrupt):
    pto = tmp_path / "ptoas" / "unit.pto"
    pto.parent.mkdir()
    pto.write_text("module {}")
    cpp = pto.with_suffix(".cpp")
    cpp.write_text("old cpp")
    flags = ["--enable-bufid_sync", "--pto-level=level2", "--pto-arch", "a5"]
    write_sync_metadata(pto, passes.AutoSyncStrategy.BUFID, flags)
    if corrupt:
        pto.with_suffix(".json").write_text('{"sync_strategy":"invalid"}')
    os.utime(pto, (1, 1))
    os.utime(cpp, (2, 2))
    os.utime(pto.with_suffix(".json"), (3, 3))
    calls = []

    def run(binary, pto_path, out_cpp):
        calls.append(pto_path)
        out_cpp.write_text("// new body")

    monkeypatch.setattr(pto_rebuild, "_run_ptoas", run)
    if corrupt:
        with pytest.raises(ValueError, match="Invalid PTOAS compile metadata"):
            pto_rebuild._rebuild_one_dir(tmp_path, tmp_path, "ptoas")
        assert not calls
    else:
        pto_rebuild._rebuild_one_dir(tmp_path, tmp_path, "ptoas")
        assert calls == [pto]


@pytest.mark.parametrize("metadata", [None, {}, {"sync_strategy": "event"}])
def test_legacy_metadata_defaults_to_event(tmp_path, metadata):
    path = tmp_path / "unit.pto"
    if metadata is not None:
        path.with_suffix(".json").write_text(json.dumps(metadata))
    legacy = ["--enable-insert-sync", "--pto-level=level2"]
    assert read_sync_metadata(path, legacy) == legacy


@pytest.mark.parametrize(
    "metadata",
    [
        "{",
        "null",
        "[]",
        '{"sync_strategy": null}',
        '{"sync_strategy": "unified"}',
        '{"sync_strategy": "bufid"}',
        '{"ptoas_flags": "bad"}',
        '{"sync_strategy": "event", "group_scoped_wrappers": "false"}',
        '{"sync_strategy": "event", "ptoas_flags": ["--enable-bufid_sync"]}',
    ],
)
def test_corrupt_metadata_never_silently_uses_event(tmp_path, metadata):
    path = tmp_path / "unit.pto"
    path.with_suffix(".json").write_text(metadata)
    with pytest.raises(ValueError, match="Invalid PTOAS compile metadata"):
        read_sync_metadata(path, ["--enable-insert-sync", "--pto-level=level2"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
