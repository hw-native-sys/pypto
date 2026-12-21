# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import json
import re
from contextlib import nullcontext
from pathlib import Path

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType, _ptoas_buffer_sync, pto_backend
from pypto.backend._ptoas_config import PTOAS_BUFFER_ID_SYNC_MARKER
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.driver import PartialCodegenError
from pypto.runtime.debug import pto_rebuild


def _member(**attrs) -> ir.Function:
    span = ir.Span.unknown()
    return ir.Function("peer", [], [], ir.SeqStmts([], span), span, attrs=attrs)


@pytest.mark.parametrize("callee", ["copy_pairs", "merge_pairs"])
def test_vpto_runtime_guard_follows_graph_registrations(tmp_path, monkeypatch, callee):
    # Both kernels are emitted. The graph selects which one actually needs
    # a runtime wrapper, including the indirect call to the VPTO kernel.
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def copy_pairs(self, x: pl.Tensor[[1, 128], pl.FP32],
                   out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]) -> pl.Tensor[[1, 128], pl.FP32]:
        a = pl.load(x, [0, 0], [1, 128])
        return pl.store(a, [0, 0], out)

    @pl.function(type=pl.FunctionType.InCore)
    def merge_pairs(self, x: pl.Tensor[[1, 128], pl.FP32],
                    out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]) -> pl.Tensor[[1, 128], pl.FP32]:
        a = pl.load(x, [0, 0], [1, 128])
        b = pl.tile.merge_sort(a, a, a, a, lengths=(32, 32, 0, 0), offsets=(0, 64, 0, 0), out_cols=128)
        return pl.store(b, [0, 0], out)

    @pl.function(type=pl.FunctionType.Graph)
    def step(self, x: pl.Tensor[[1, 128], pl.FP32],
             out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]) -> pl.Tensor[[1, 128], pl.FP32]:
        out = self.{callee}(x, out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[1, 128], pl.FP32],
             out: pl.Out[pl.Tensor[[1, 128], pl.FP32]]) -> pl.Tensor[[1, 128], pl.FP32]:
        out = self.step(x, out)
        return out
""")

    def fake_run_ptoas(pto_path, output_path, ptoas_flags=None):
        Path(output_path).write_bytes(b"\x7fELF" if Path(output_path).suffix == ".o" else b"// generated")

    monkeypatch.setattr(pto_backend, "_run_ptoas", fake_run_ptoas)
    rejected = callee == "merge_pairs"
    expected = (
        pytest.raises(PartialCodegenError, match="VPTO object compilation") if rejected else nullcontext()
    )
    with passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH), expected:
        ir.compile(program, output_dir=str(tmp_path), backend_type=BackendType.Ascend950, dump_passes=False)
    assert (tmp_path / "kernels/aiv/merge_pairs.o").read_bytes() == b"\x7fELF"
    config = tmp_path / "kernel_config.py"
    if rejected:
        assert not config.exists()
    else:
        assert (tmp_path / "orchestration/main.cpp").is_file()
        assert "copy_pairs.cpp" in config.read_text() and "merge_pairs" not in config.read_text()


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
    result_files = {}
    pto_code = 'module attributes {pto.target_arch = "a5"} {\n  func.func @aic()\n}\n'

    pto_backend._emit_group_output(
        result_files,
        "mixed",
        members,
        pto_code,
        output_dir=str(tmp_path),
        skip_ptoas=True,
    )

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
        pto_backend._emit_group_output(
            {},
            "mixed",
            members,
            'module attributes {pto.target_arch = "a5"} {\n}\n',
            output_dir="unused",
            skip_ptoas=True,
        )


def test_buffer_id_sync_marker_requires_a5_pto():
    members = [_member(ptoas_buffer_id_sync=True)]

    with pytest.raises(ValueError, match="ptoas_buffer_id_sync requires A5 PTO code generation"):
        pto_backend._emit_group_output(
            {},
            "mixed",
            members,
            'module attributes {pto.target_arch = "a2a3"} {\n}\n',
            output_dir="unused",
            skip_ptoas=True,
        )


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
