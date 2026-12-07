# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import os
import re
import sys
from pathlib import Path
from types import SimpleNamespace

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType, _ptoas_buffer_sync, pto_backend
from pypto.backend._ptoas_config import PTOAS_BUFFER_ID_SYNC_MARKER
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.runtime._artifact_sources import read_kernel_config
from pypto.runtime.debug import pto_rebuild


def _member(**attrs) -> ir.Function:
    span = ir.Span.unknown()
    return ir.Function("peer", [], [], ir.SeqStmts([], span), span, attrs=attrs)


def _emit_raw_group(members, pto, *, group=None, default=passes.AutoSyncStrategy.EVENT):
    unit = pto_backend._CodegenUnit(
        group.name if group is not None else "mixed",
        pto,
        members,
        True,
        pto_backend.StageRecord(name="test", start=0),
        group=group,
    )
    result = pto_backend._emit_unit(unit, "", skip_ptoas=True, sync_strategy=default)
    if result.error is not None:
        raise result.error
    return result.files


def test_mixed_group_can_delegate_memory_planning_to_ptoas():
    members = [_member(ptoas_plan_memory=True), _member(ptoas_plan_memory=True)]

    assert (
        pto_backend._group_memory_planner(members, passes.MemoryPlanner.PYPTO) == passes.MemoryPlanner.PTOAS
    )


def test_mixed_group_rejects_inconsistent_memory_planning_options():
    members = [_member(ptoas_plan_memory=True), _member(ptoas_plan_memory=False)]

    with pytest.raises(ValueError, match="Grouped kernels must agree on ptoas_plan_memory"):
        pto_backend._group_memory_planner(members, passes.MemoryPlanner.PYPTO)


def test_local_ptoas_planning_legalizes_mixed_fp4_cast_before_outlining(tmp_path):
    @pl.program
    class MixedCast:
        @pl.function(type=pl.FunctionType.InCore)
        def project(
            self,
            src: pl.Tensor[[32, 128], pl.FP4E2M1X2],
            out: pl.Out[pl.Tensor[[32, 256], pl.FP8E4M3FN]],
        ) -> pl.Tensor[[32, 256], pl.FP8E4M3FN]:
            peer = pl.import_peer_buffer(name="c2v")
            pl.aic_initialize_pipe(peer, dir_mask=1, slot_size=512, ptoas_plan_memory=True)
            local = pl.reserve_buffer(name="c2v", size=1024)
            pl.aiv_initialize_pipe(local, dir_mask=1, slot_size=512, ptoas_plan_memory=True)
            packed = pl.load(src, [0, 0], [32, 128])
            decoded = pl.cast(packed, pl.FP8E4M3FN)
            return pl.store(decoded, [0, 0], out)

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.PYPTO):
        ir.compile(
            MixedCast,
            output_dir=str(tmp_path),
            backend_type=BackendType.Ascend950,
            skip_ptoas=True,
            dump_passes=False,
        )
    (pto_file,) = (tmp_path / "kernels").glob("*.pto")
    pto = pto_file.read_text()
    assert pto.count("pto.tcvt") == 3
    assert "pto.alloc_tile addr" not in pto


def test_mixed_group_keeps_ptoas_options_when_rebuilding(tmp_path, monkeypatch):
    members = [_member(ptoas_plan_memory=True, ptoas_buffer_id_sync=True) for _ in range(2)]
    pto_code = 'module attributes {pto.target_arch = "a5"} {\n  func.func @aic()\n}\n'

    result_files = _emit_raw_group(members, pto_code)

    emitted = result_files["kernels/mixed.pto"]
    assert emitted.splitlines()[1] == PTOAS_BUFFER_ID_SYNC_MARKER
    expected_flags = ["--enable-bufid_sync", "--pto-level=level2"]
    assert pto_rebuild._ptoas_flags(emitted) == expected_flags

    def fake_run_ptoas(pto_path, output_path, ptoas_flags=None):
        assert Path(pto_path).read_text() == emitted
        assert ptoas_flags == [*expected_flags, "--pto-arch", "a5"]
        Path(output_path).write_text("generated cpp")

    monkeypatch.setattr(pto_backend, "_run_ptoas", fake_run_ptoas)
    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a5"])
    planner = pto_backend._group_memory_planner(members, passes.MemoryPlanner.PYPTO)
    assert pto_backend._compile_pto_module(emitted, "mixed", str(tmp_path), planner) == "generated cpp"
    path = tmp_path / "ptoas" / "mixed.pto"
    assert json.loads(path.with_suffix(".json").read_text()) == {
        "sync_strategy": "bufid",
        "ptoas_flags": [*expected_flags, "--pto-arch", "a5"],
    }
    assert pto_rebuild.read_sync_metadata(path, pto_rebuild._ptoas_flags(emitted)) == [
        *expected_flags,
        "--pto-arch",
        "a5",
    ]
    path.with_suffix(".json").unlink()
    assert pto_rebuild.read_sync_metadata(path, pto_rebuild._ptoas_flags(emitted)) == expected_flags


def test_mixed_group_rejects_inconsistent_buffer_id_sync_options():
    members = [_member(ptoas_buffer_id_sync=True), _member(ptoas_buffer_id_sync=False)]

    with pytest.raises(ValueError, match="Grouped kernels must agree on ptoas_buffer_id_sync"):
        _emit_raw_group(members, 'module attributes {pto.target_arch = "a5"} {\n}\n')


def test_buffer_id_sync_marker_requires_a5_pto():
    members = [_member(ptoas_buffer_id_sync=True)]

    with pytest.raises(ValueError, match="ptoas_buffer_id_sync requires A5 PTO code generation"):
        _emit_raw_group(members, 'module attributes {pto.target_arch = "a2a3"} {\n}\n')


def test_explicit_group_policy_applies_to_both_members_and_rejects_conflicts():
    span = ir.Span.unknown()

    def kernel(name, kind, **attrs):
        return ir.Function(name, [], [], ir.SeqStmts([], span), span, type=kind, attrs=attrs)

    # A hand-written Group has its own declaration, independent of each member.
    group = kernel("pair", ir.FunctionType.Group, sync_strategy="EVENT")
    cube = kernel("cube", ir.FunctionType.AIC)
    vector = kernel("vector", ir.FunctionType.AIV)
    pto = 'module attributes {pto.target_arch = "a5"} {\n}\n'
    files = _emit_raw_group([cube, vector], pto, group=group, default=passes.AutoSyncStrategy.BUFID)
    assert files["kernels/pair.pto"] == pto

    other = kernel("other", ir.FunctionType.AIV, sync_strategy="BUFID")
    with pytest.raises(ValueError, match="same PTOAS unit must agree"):
        _emit_raw_group([cube, other], pto, group=group)
    manual_peers = [_member(ptoas_buffer_id_sync=True), _member(ptoas_buffer_id_sync=True)]
    with pytest.raises(ValueError, match="EVENT conflicts with ptoas_buffer_id_sync=True"):
        _emit_raw_group(manual_peers, pto, group=group)


@pytest.mark.parametrize("grouped", [False, True], ids=["imported-peer", "group"])
def test_compiled_peer_pair_honors_one_declaration(tmp_path, grouped):
    peer_strategy = None if grouped else pl.AutoSyncStrategy.BUFID
    group_strategy = pl.AutoSyncStrategy.BUFID if grouped else None

    @pl.program
    class Peers:
        @pl.function(type=pl.FunctionType.AIC)
        def producer(self, x: pl.Tensor[[16, 16], pl.FP16]):
            peer = pl.import_peer_buffer(name="c2v", peer_func="consumer")
            pl.aic_initialize_pipe(peer, dir_mask=1, slot_size=1024, slot_num=2)
            mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs = pl.move(mat, target_memory=pl.Mem.Left)
            rhs = pl.move(mat, target_memory=pl.Mem.Right)
            pl.tpush_to_aiv(pl.matmul(lhs, rhs), split=0)

        @pl.function(type=pl.FunctionType.AIV)
        def consumer(self, out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            pl.func_attr({"sync_strategy": peer_strategy})
            local = pl.reserve_buffer(name="c2v", size=2048)
            pl.aiv_initialize_pipe(local, dir_mask=1, slot_size=1024, slot_num=2)
            tile = pl.tpop_from_aic(shape=[16, 16], dtype=pl.FP32, split=0)
            pl.store(tile, [0, 0], out)
            pl.tfree_to_aic(tile)

        @pl.function(type=pl.FunctionType.Group)
        def pair(self, x: pl.Tensor[[16, 16], pl.FP16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
            pl.func_attr({"sync_strategy": group_strategy})
            self.producer(x)
            self.consumer(out)

    # Without a Group, the producer still imports the consumer's body for its pipe storage.
    members = [f for f in Peers.functions.values() if f.func_type != ir.FunctionType.Group]
    program = Peers if grouped else ir.Program(members, Peers.name, Peers.span)
    ir.compile(
        program,
        backend_type=BackendType.Ascend950,
        output_dir=str(tmp_path),
        dump_passes=False,
        skip_ptoas=True,
    )
    pto = (tmp_path / ("kernels/pair.pto" if grouped else "kernels/aic/producer.pto")).read_text()
    assert "func.func @consumer(" in pto and "func.func @producer(" in pto
    assert PTOAS_BUFFER_ID_SYNC_MARKER in pto.splitlines()


@pytest.mark.ptoas_compile
@pytest.mark.skipif(find_ptoas_binary() is None, reason="PTOAS is required to verify compiled wrappers")
def test_shared_group_entries_keep_their_unit_through_dispatch_and_replay(tmp_path, monkeypatch):
    @pl.program
    class Shared:
        @pl.function(type=pl.FunctionType.AIC)
        def cube(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            v: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            mat = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs = pl.move(mat, target_memory=pl.Mem.Left)
            rhs = pl.move(mat, target_memory=pl.Mem.Right)
            pl.store(pl.matmul(lhs, rhs), [0, 0], c)

        @pl.function(type=pl.FunctionType.AIV)
        def vector(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            v: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            val = pl.load(x, [0, 0], [16, 16])
            pl.store(pl.add(val, 1.0), [0, 0], v)

        @pl.function(type=pl.FunctionType.Group)
        def bufid(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            v: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            pl.func_attr({"sync_strategy": pl.AutoSyncStrategy.BUFID})
            self.cube(x, c, v)
            self.vector(x, c, v)

        @pl.function(type=pl.FunctionType.Group)
        def event(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            v: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            self.cube(x, c, v)
            self.vector(x, c, v)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self,
            x: pl.Tensor[[16, 16], pl.FP16],
            c1: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            v1: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            c2: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            v2: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
            c3: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            v3: pl.Out[pl.Tensor[[16, 16], pl.FP16]],
        ):
            self.bufid(x, c1, v1)
            self.event(x, c2, v2)
            self.vector(x, c3, v3)

    ir.compile(Shared, backend_type=BackendType.Ascend950, output_dir=str(tmp_path), dump_passes=False)
    # Reading the generated config only needs the names of its tensor directions.
    directions = SimpleNamespace(IN="IN", OUT="OUT")
    monkeypatch.setitem(sys.modules, "simpler.task_interface", SimpleNamespace(ArgDirection=directions))
    kernels = read_kernel_config(tmp_path / "kernel_config.py").KERNELS
    paths = {Path(kernel["source"]).relative_to(tmp_path).as_posix(): kernel["func_id"] for kernel in kernels}
    grouped = {
        unit: {f"kernels/aic/{unit}/cube.cpp", f"kernels/aiv/{unit}/vector.cpp"}
        for unit in ("bufid", "event")
    }
    assert paths.keys() == grouped["bufid"] | grouped["event"] | {"kernels/aiv/vector.cpp"}
    assert len(set(paths.values())) == 5
    for path in paths:
        assert ("get_buf(" in (tmp_path / path).read_text()) == (path in grouped["bufid"])

    # Equal tensor signatures still need different IDs in the orchestration.
    orch = (tmp_path / "orchestration/main.cpp").read_text()
    for unit in grouped:
        mixed_ids = f"{{{paths[f'kernels/aic/{unit}/cube.cpp']}, {paths[f'kernels/aiv/{unit}/vector.cpp']},"
        assert mixed_ids in orch
    assert f"rt_submit_aiv_task({paths['kernels/aiv/vector.cpp']}," in orch

    for unit, expected in {**grouped, "vector": {"kernels/aiv/vector.cpp"}}.items():
        other = {path: (tmp_path / path).read_bytes() for path in paths.keys() - expected}
        os.utime(tmp_path / f"ptoas/{unit}.cpp", (1, 1))
        assert set(pto_rebuild.rebuild_kernel_cpp_from_pto(tmp_path)) == expected
        for path in expected:
            assert ("get_buf(" in (tmp_path / path).read_text()) == (unit == "bufid")
        assert all((tmp_path / path).read_bytes() == content for path, content in other.items())


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("spelling", ["custom", "generic-with-comment", "generic-with-escape"])
@pytest.mark.ptoas_compile
def test_dynamic_manual_owner_compiles_and_replays_without_automatic_ids(tmp_path, ascend_backend, spelling):
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is required to check dynamic manual Buffer-ID ownership")

    # The allocator in PTOAS 0.79 otherwise puts two extra static pairs around
    # the load/store, nesting ID 0 whenever the dynamic operand also equals 0.
    def token(op, endpoint):
        if spelling == "custom":
            return f'pto.{op}_buf_dyn "{endpoint}", %id, 0'
        dialect = r"\70to" if spelling == "generic-with-escape" else "pto"
        comment = " // pipeline token\n      " if spelling == "generic-with-comment" else ""
        return (
            f'"{dialect}.{op}_buf_dyn"{comment}(%id) '
            f"{{op_type = #pto.pipe_event_type<{endpoint}>, mode = 0 : i32}} : (index) -> ()"
        )

    static_peer = """func.func @static_peer() {
    pto.get_buf "TMATMUL", 31, 0
    pto.rls_buf "TMATMUL", 31, 0
    return
  }"""
    module = f"""module attributes {{pto.target_arch = "a5"}} {{
{PTOAS_BUFFER_ID_SYNC_MARKER}
  func.func private @external()
  {static_peer if spelling == "custom" else ""}
  func.func @reuse(%src: !pto.partition_tensor_view<1x64xf32>,
                   %dst: !pto.partition_tensor_view<1x64xf32>, %id: index) {{
    %tile = pto.alloc_tile : !pto.tile_buf<vec, 1x64xf32>
    {token("get", "TLOAD")}
    pto.tload ins(%src : !pto.partition_tensor_view<1x64xf32>) outs(%tile : !pto.tile_buf<vec, 1x64xf32>)
    {token("rls", "TLOAD")}
    {token("get", "TSTORE_VEC")}
    pto.tstore ins(%tile : !pto.tile_buf<vec, 1x64xf32>) outs(%dst : !pto.partition_tensor_view<1x64xf32>)
    {token("rls", "TSTORE_VEC")}
    return
  }}
}}
"""
    compiled = pto_backend._compile_pto_module(module, "reuse", str(tmp_path), passes.MemoryPlanner.PTOAS)
    replayed = tmp_path / "replayed.cpp"
    pto_rebuild._run_ptoas(binary, tmp_path / "ptoas/reuse.pto", replayed)
    for cpp in (compiled, replayed.read_text()):
        if spelling == "custom":
            assert "get_buf(PIPE_M, 31, 0)" in cpp
            assert "rls_buf(PIPE_M, 31, 0)" in cpp
        for pipe in ("MTE2", "MTE3"):
            for op in ("get_buf", "rls_buf"):
                assert cpp.count(f"{op}(PIPE_{pipe},") == 1
                assert f"{op}(PIPE_{pipe}, 0," not in cpp


@pytest.mark.ptoas_compile
@pytest.mark.skipif(find_ptoas_binary() is None, reason="PTOAS is required to compile the mixed kernel")
def test_outlined_manual_peers_keep_dynamic_token_ownership(tmp_path):
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def transfer(
            self,
            a: pl.Tensor[[16, 16], pl.FP16],
            b: pl.Tensor[[16, 16], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            token: pl.Scalar[pl.INDEX],
        ):
            peer = pl.import_peer_buffer(name="c2v")
            pl.aic_initialize_pipe(peer, dir_mask=1, slot_size=1024, slot_num=2, ptoas_buffer_id_sync=True)
            local = pl.reserve_buffer(name="c2v", size=2048)
            pl.aiv_initialize_pipe(local, dir_mask=1, slot_size=1024, slot_num=2, ptoas_buffer_id_sync=True)
            lhs = pl.move(pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Left)
            rhs = pl.move(pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat), target_memory=pl.Mem.Right)
            pl.system.get_buf(token, pipe=pl.PipeType.M)
            acc = pl.matmul(lhs, rhs)
            pl.system.rls_buf(token, pipe=pl.PipeType.M)
            pl.system.get_buf(token, pipe=pl.PipeType.FIX)
            pl.tpush_to_aiv(acc, split=0)
            pl.system.rls_buf(token, pipe=pl.PipeType.FIX)
            received = pl.tpop_from_aic(shape=[16, 16], dtype=pl.FP32, split=0)
            pl.system.get_buf(token, pipe=pl.PipeType.MTE3)
            pl.store(received, [0, 0], out)
            pl.system.rls_buf(token, pipe=pl.PipeType.MTE3)
            pl.tfree_to_aic(received)

    ir.compile(Program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, dump_passes=False)
    (module,) = (tmp_path / "ptoas").glob("*.pto")
    pto = module.read_text()
    assert PTOAS_BUFFER_ID_SYNC_MARKER in pto.splitlines()
    assert pto.count("pto.get_buf_dyn ") == pto.count("pto.rls_buf_dyn ") == 3
    for core, pipes in [("aic", ["M", "FIX"]), ("aiv", ["MTE3"])]:
        (wrapper,) = (tmp_path / "kernels" / core).glob("*.cpp")
        text = wrapper.read_text()
        _, _, start, end = pto_backend._find_ptoas_function(wrapper.stem, text)
        body = text[start:end]
        for op in ("get_buf", "rls_buf"):
            assert body.count(f"{op}(") == len(pipes)
            for pipe in pipes:
                assert re.search(rf"{op}\(PIPE_{pipe},\s*[a-zA-Z_]\w*,\s*0\)", body)


def test_auto_only_and_default_event_do_not_probe_manual_ownership(tmp_path):
    path = tmp_path / "group.pto"
    path.write_text("module {}")
    flags = ["--enable-bufid_sync", "--pto-level=level2"]
    assert _ptoas_buffer_sync.resolve_buffer_id_flags("unused", path, flags) == flags
    path.write_text('pto.get_buf_dyn "TLOAD", %id, 0')
    flags = ["--enable-insert-sync", "--pto-level=level3"]
    assert _ptoas_buffer_sync.resolve_buffer_id_flags("unused", path, flags) == flags


def test_token_mention_in_comment_of_empty_module_preserves_bufid(tmp_path, monkeypatch):
    path = tmp_path / "group.pto"
    path.write_text('// pto.get_buf_dyn\n#loc = loc("pto.rls_buf_dyn":1:1)\nmodule {}')
    flags = ["--enable-bufid_sync", "--pto-level=level2"]
    monkeypatch.setattr(_ptoas_buffer_sync, "_emit_ir", lambda *args: "module {\n}\n")
    assert _ptoas_buffer_sync.resolve_buffer_id_flags("ptoas", path, flags) == flags


@pytest.mark.ptoas_compile
@pytest.mark.parametrize(
    "target",
    [
        "",
        'attributes {pto.target_arch = "a2a3"}',
        'attributes {pto.target_arch = "a5", pto.backend = "vpto"}',
    ],
)
def test_replay_keeps_manual_bufid_target_check(tmp_path, target):
    binary = find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is required to resolve the edited module target")
    path = tmp_path / "edited.pto"
    path.write_text(f"""module {target} {{
{PTOAS_BUFFER_ID_SYNC_MARKER}
  func.func @manual(%src: !pto.partition_tensor_view<1x64xf32>, %dst: !pto.partition_tensor_view<1x64xf32>) {{
    %tile = pto.alloc_tile : !pto.tile_buf<vec, 1x64xf32>
    pto.get_buf "TLOAD", 31, 0
    pto.tload ins(%src : !pto.partition_tensor_view<1x64xf32>) outs(%tile : !pto.tile_buf<vec, 1x64xf32>)
    pto.rls_buf "TLOAD", 31, 0
    pto.get_buf "TSTORE_VEC", 31, 0
    pto.tstore ins(%tile : !pto.tile_buf<vec, 1x64xf32>) outs(%dst : !pto.partition_tensor_view<1x64xf32>)
    pto.rls_buf "TSTORE_VEC", 31, 0
    return
  }}
}}
""")
    with pytest.raises(ValueError, match="requires A5 PTO code generation with the EmitC backend"):
        pto_rebuild._run_ptoas(binary, path, tmp_path / "edited.cpp")


@pytest.mark.parametrize("patched", [False, True])
def test_replay_rechecks_mixed_manual_ownership_after_edit(tmp_path, monkeypatch, patched):
    flags = ["--enable-bufid_sync", "--pto-level=level3"]
    dynamic = "    pto.get_buf_dyn[#pto.pipe_event_type<TLOAD>, %arg0, 0]"
    static = "    pto.get_buf[#pto.pipe_event_type<TLOAD>, 0, 0]"
    path = tmp_path / "group.pto"
    path.write_text(f"""module attributes {{pto.target_arch = "a5", pto.backend = "emitc"}} {{
{PTOAS_BUFFER_ID_SYNC_MARKER}
  func.func private @external()
  func.func @manual(%arg0: index) {{
{dynamic}
{static}
    return
  }}
  func.func @peer() {{
    return
  }}
}}
""")
    calls = []

    def emit_ir(binary, source, inspect_flags):
        calls.append(inspect_flags)
        if "--enable-bufid_sync" not in inspect_flags:
            return source
        probe = source if patched else source.replace("    pto.tload", f"{static}\n    pto.tload")
        return probe

    monkeypatch.setattr(_ptoas_buffer_sync, "_emit_ir", emit_ir)
    # One manually inserted static op protects its entire function on v0.79.
    assert _ptoas_buffer_sync.resolve_buffer_id_flags("ptoas", path, flags) == flags
    assert calls == [["--pto-level=level3"]]
    path.write_text(path.read_text().replace(static + "\n", ""))
    if patched:
        assert _ptoas_buffer_sync.resolve_buffer_id_flags("ptoas", path, flags) == flags
    else:
        with pytest.raises(ValueError, match="only dynamic manual Buffer-IDs"):
            _ptoas_buffer_sync.resolve_buffer_id_flags("ptoas", path, flags)
    assert calls[-1] == ["--pto-arch=a5", "--pto-level=level2", "--enable-bufid_sync"]
