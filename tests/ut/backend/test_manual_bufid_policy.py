# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------


"""Resolve manual Buffer-ID ownership on both compile and edited replay invocations."""

import json
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from pypto import passes
from pypto.backend import BackendType, _ptoas_buffer_sync, pto_backend
from pypto.runtime.debug import pto_rebuild

_DYNAMIC = """  func.func @manual(%slot: index) {
    pto.get_buf_dyn "TMATMUL", %slot, 0
    pto.rls_buf_dyn "TMATMUL", %slot, 0
    return
  }
"""
_STATIC = _DYNAMIC.replace("_dyn", "").replace(", %slot", ", 0").replace("@manual", "@fixed")
_AUTO = "  func.func @automatic() {\n    return\n  }\n"
_BUFID = "--enable-bufid_sync"
_DYNAMIC_MODULE = """!view = !pto.partition_tensor_view<1x64xf32>
module {
  func.func @probe(%src: !view, %dst: !view, %id: index) {
    %tile = pto.alloc_tile : !pto.tile_buf<vec, 1x64xf32>
    pto.get_buf_dyn "TLOAD", %id, 0
    pto.tload ins(%src : !view) outs(%tile : !pto.tile_buf<vec, 1x64xf32>)
    pto.rls_buf_dyn "TLOAD", %id, 0
    pto.get_buf_dyn "TSTORE_VEC", %id, 0
    pto.tstore ins(%tile : !pto.tile_buf<vec, 1x64xf32>) outs(%dst : !view)
    pto.rls_buf_dyn "TSTORE_VEC", %id, 0
    return
  }
}"""
_A5_FLAGS = ["--pto-level=level3", "--pto-arch", "a5"]


def _canonical_module(functions):
    return 'module attributes {pto.target_arch = "a5", pto.backend = "emitc"} {\n' + functions + "}\n"


def test_compile_and_edited_replay_share_manual_ownership_policy(tmp_path, monkeypatch):
    def emit(binary, source, flags):
        assert _BUFID not in flags
        return _canonical_module(source)

    invocations = []

    def compile_pto(argv, **kwargs):
        invocations.append(argv[4:])
        Path(argv[3]).write_text("AICORE void manual() {}")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(pto_backend, "_get_extra_ptoas_flags", lambda: ["--pto-arch", "a5"])
    monkeypatch.setattr(pto_backend, "_find_ptoas_binary", lambda: "ptoas")
    monkeypatch.setattr(pto_backend, "_check_ptoas_version", lambda _: None)
    monkeypatch.setattr(pto_rebuild, "_check_ptoas_version", lambda _: None)
    monkeypatch.setattr(_ptoas_buffer_sync, "_emit_ir", emit)
    monkeypatch.setattr(pto_backend.subprocess, "run", compile_pto)
    pto_backend._compile_pto_module(
        _DYNAMIC, "unit", str(tmp_path), sync_strategy=passes.AutoSyncStrategy.BUFID
    )
    path = tmp_path / "ptoas" / "unit.pto"
    assert invocations == [_A5_FLAGS]
    assert json.loads(path.with_suffix(".json").read_text()) == {
        "sync_strategy": "bufid",
        "ptoas_flags": [_BUFID, *_A5_FLAGS],
    }

    for source, expected in [
        (_DYNAMIC + _STATIC, _A5_FLAGS),
        (_STATIC, _A5_FLAGS),
        (_AUTO, [_BUFID, *_A5_FLAGS]),
    ]:
        path.write_text(source)
        pto_rebuild._run_ptoas("ptoas", path, path.with_suffix(".cpp"))
        assert invocations[-1] == expected
    for manual in (_DYNAMIC, _STATIC):
        path.write_text(manual + _AUTO)
        with pytest.raises(
            ValueError,
            match=r"manual and automatic.*AutoSyncStrategy\.EVENT.*ptoas_buffer_id_sync=False",
        ):
            pto_rebuild._run_ptoas("ptoas", path, path.with_suffix(".cpp"))
        with pytest.raises(ValueError, match="manual and automatic"):
            pto_backend._compile_pto_module(
                manual + _AUTO, "mixed", str(tmp_path), sync_strategy=passes.AutoSyncStrategy.BUFID
            )
    assert len(invocations) == 4


@pytest.mark.ptoas_compile
@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize(("kind", "suffix"), [("vf", "_tile_adapter"), ("simt", "_adapter")])
def test_manual_bufid_with_private_adapter_compiles_and_replays(tmp_path, ascend_backend, kind, suffix):
    binary = pto_backend._find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is not installed")

    # EmitVFAdapter forwards the caller's tile to an external device function.
    # Only the entry owns the tokens, even though the adapter has a body.
    helper = f"__pypto_{kind}_probe_0"
    adapter = helper + suffix
    source = f"""!tile = !pto.tile_buf<vec, 1x64xf32>
module attributes {{pto.kernel_kind = #pto.kernel_kind<vector>}} {{
  func.func @probe(%tile: !tile) {{
    pto.get_buf "TVEC", 7, 0
    func.call @{adapter}(%tile) : (!tile) -> ()
    pto.rls_buf "TVEC", 7, 0
    return
  }}
  func.func private @{helper}(!pto.ptr<f32, ub>)
  func.func private @{adapter}(%arg0: !tile)
      attributes {{pto.ptodsl.subkernel_helper = "simd", pto.tileop.effects = ["readwrite"]}} {{
    %ptr = pto.tile_buf_addr %arg0 : !tile -> !pto.ptr<f32, ub>
    func.call @{helper}(%ptr) : (!pto.ptr<f32, ub>) -> ()
    return
  }}
}}"""
    cpp = pto_backend._compile_pto_module(
        source, "unit", str(tmp_path), sync_strategy=passes.AutoSyncStrategy.BUFID
    )
    path = tmp_path / "ptoas" / "unit.pto"
    replay = tmp_path / "replay.cpp"
    pto_rebuild._run_ptoas(binary, path, replay)
    for text in (cpp, replay.read_text()):
        assert text.count("get_buf(PIPE_V, 7, 0)") == text.count("rls_buf(PIPE_V, 7, 0)") == 1

    # A real peer still needs automatic synchronization, even if it is private.
    peer = _AUTO.replace("func.func @automatic", "func.func private @automatic")
    path.write_text(source[:-1] + peer + "}")
    with pytest.raises(ValueError, match="manual and automatic"):
        pto_rebuild._run_ptoas(binary, path, replay)


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_real_ptoas_rechecks_edited_module_and_preserves_last_valid_output(tmp_path, ascend_backend):
    binary = pto_backend._find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is not installed")

    # The load and store on separate pipes make automatic synchronization observable.
    # Start with dynamic ownership, then edit the emitted PTO under its original sidecar.
    source = _DYNAMIC_MODULE
    preamble, kernel = source.split("module {", 1)
    kernel = kernel.rsplit("}", 1)[0]
    automatic = "\n".join(
        line for line in kernel.splitlines() if "pto.get_buf" not in line and "pto.rls_buf" not in line
    ).replace("@probe", "@automatic")
    fixed = kernel.replace("_buf_dyn", "_buf").replace(", %id, 0", ", 17, 0")
    cpp = pto_backend._compile_pto_module(
        source, "unit", str(tmp_path), passes.MemoryPlanner.PTOAS, sync_strategy=passes.AutoSyncStrategy.BUFID
    )
    assert cpp.count("get_buf(") == cpp.count("rls_buf(") == 2
    assert "get_buf(PIPE_MTE2, 0, 0)" not in cpp

    path = tmp_path / "ptoas" / "unit.pto"
    output = path.with_suffix(".cpp")
    path.write_text(f"{preamble}module {{{fixed}\n}}")
    pto_rebuild._run_ptoas(binary, path, output)
    static_cpp = output.read_text()
    assert static_cpp.count("get_buf(") == static_cpp.count("rls_buf(") == 2
    assert "get_buf(PIPE_MTE2, 17, 0)" in static_cpp
    assert "get_buf(PIPE_MTE3, 17, 0)" in static_cpp
    path.write_text(f"{preamble}module {{{automatic}\n}}")
    pto_rebuild._run_ptoas(binary, path, output)
    auto_cpp = output.read_text()
    assert re.search(r"get_buf\(PIPE_MTE2, \d+, 0\)", auto_cpp)
    assert re.search(r"get_buf\(PIPE_MTE3, \d+, 0\)", auto_cpp)

    for manual in (fixed, kernel):
        path.write_text(f"{preamble}module {{{manual}{automatic}\n}}")
        with pytest.raises(ValueError, match="manual and automatic"):
            pto_rebuild._run_ptoas(binary, path, output)
        assert output.read_text() == auto_cpp
