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
import subprocess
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
_A5_FLAGS = ["--pto-level=level3", "--pto-arch", "a5"]


def _canonical_module(functions):
    return 'module attributes {pto.target_arch = "a5", pto.backend = "emitc"} {\n' + functions + "}\n"


def test_compile_and_edited_replay_share_manual_ownership_policy(tmp_path, monkeypatch):
    # Stand in for the native canonical printer and the two-stage hazard probe.
    # The affected binary inserts an additional static op in the dynamic-only probe.
    def emit(binary, source, flags):
        if source == _ptoas_buffer_sync._DYNAMIC_PROBE:
            assert _BUFID in flags
            return _DYNAMIC.replace("    return", '    pto.get_buf "TMATMUL", 0, 0\n    return')
        assert _BUFID not in flags
        return _canonical_module(source)

    invocations = []

    def compile_pto(argv, **kwargs):
        invocations.append(argv[4:])
        Path(argv[3]).write_text("AICORE void manual() {}")
        return SimpleNamespace(returncode=0)

    handler = SimpleNamespace(get_extra_ptoas_flags=lambda: ["--pto-arch", "a5"])
    monkeypatch.setattr(pto_backend._backend_core, "get_handler", lambda: handler)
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
        (_STATIC + _AUTO, [_BUFID, *_A5_FLAGS]),
        (_AUTO, [_BUFID, *_A5_FLAGS]),
    ]:
        path.write_text(source)
        pto_rebuild._run_ptoas("ptoas", path, path.with_suffix(".cpp"))
        assert invocations[-1] == expected
    path.write_text(_DYNAMIC + _AUTO)
    with pytest.raises(
        ValueError,
        match=r"dynamic manual.*sync_strategy=passes\.AutoSyncStrategy\.EVENT.*ptoas_buffer_id_sync=False",
    ):
        pto_rebuild._run_ptoas("ptoas", path, path.with_suffix(".cpp"))
    assert len(invocations) == 4


def test_fixed_compiler_preserves_mixed_dynamic_and_automatic_functions(tmp_path, monkeypatch):
    flags = [_BUFID, *_A5_FLAGS]
    pto = tmp_path / "unit.pto"
    pto.write_text(_DYNAMIC + _AUTO)
    monkeypatch.setattr(
        _ptoas_buffer_sync,
        "_emit_ir",
        lambda binary, source, flags: _canonical_module(
            _DYNAMIC if source == _ptoas_buffer_sync._DYNAMIC_PROBE else source
        ),
    )
    assert _ptoas_buffer_sync.resolve_buffer_id_flags("ptoas", pto, flags) == flags


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_real_ptoas_rechecks_edited_module_and_preserves_automatic_peer(tmp_path, ascend_backend):
    binary = pto_backend._find_ptoas_binary()
    if binary is None:
        pytest.skip("PTOAS is not installed")

    # The load and store on separate pipes make automatic synchronization observable.
    # Start with dynamic ownership, then edit the emitted PTO under its original sidecar.
    source = _ptoas_buffer_sync._DYNAMIC_PROBE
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
    path.write_text(f"{preamble}module {{{fixed}{automatic}\n}}")
    pto_rebuild._run_ptoas(binary, path, output)
    static_cpp, auto_cpp = output.read_text().split("AICORE void automatic", 1)
    assert static_cpp.count("get_buf(") == static_cpp.count("rls_buf(") == 2
    assert "get_buf(PIPE_MTE2, 17, 0)" in static_cpp
    assert "get_buf(PIPE_MTE3, 17, 0)" in static_cpp
    assert re.search(r"get_buf\(PIPE_MTE2, \d+, 0\)", auto_cpp)
    assert re.search(r"get_buf\(PIPE_MTE3, \d+, 0\)", auto_cpp)

    path.write_text(f"{preamble}module {{{kernel}{automatic}\n}}")
    # A fixed development backend can retain automatic insertion on the peer;
    # compare against a direct, unguarded invocation on the same dynamic kernel.
    unguarded = subprocess.run(
        [binary, "-", "-o", "-", "--pto-arch=a5", "--pto-level=level2", _BUFID],
        input=source,
        capture_output=True,
        text=True,
        check=True,
        timeout=pto_rebuild.get_ptoas_timeout(),
    )
    if unguarded.stdout.count("get_buf(") > 2:
        with pytest.raises(ValueError, match="dynamic manual"):
            pto_rebuild._run_ptoas(binary, path, output)
    else:
        pto_rebuild._run_ptoas(binary, path, output)
        dynamic_cpp, auto_cpp = output.read_text().split("AICORE void automatic", 1)
        assert dynamic_cpp.count("get_buf(") == dynamic_cpp.count("rls_buf(") == 2
        assert "get_buf(PIPE_MTE2," in auto_cpp
