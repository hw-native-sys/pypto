# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""The public preparation command must cover the seven queued hardware cases."""

import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

from pypto.jit import JITFunction


def test_prepare_from_empty_directory_includes_failure_artifacts(tmp_path, monkeypatch, pytestconfig):
    pytestconfig.addinivalue_line("markers", "platforms(*names): supported system-test platforms")
    script = Path(__file__).resolve().parents[2] / "scripts/prepare_rdma_onboard.py"
    main = runpy.run_path(str(script))["main"]

    def fake_compile(self, *, config):
        assert Path(config.save_kernels_dir).name == self.__name__
        return SimpleNamespace(output_dir=config.save_kernels_dir)

    def prebuild(directory, platform, kind):
        assert platform == "a2a3"
        assert kind == env["BuildKind"].DISTRIBUTED
        directory = Path(directory)
        directory.mkdir(parents=True)
        (directory / "binary_manifest.json").write_text("{}")

    env = main.__globals__
    monkeypatch.setitem(sys.modules, "_rdma_onboard_case", SimpleNamespace())
    real_programs = env["_load_programs"]()
    calls = []

    def programs(*args, **kwargs):
        calls.append((args, kwargs))
        return real_programs(*args, **kwargs)

    monkeypatch.setitem(env, "_load_programs", lambda: programs)
    monkeypatch.setitem(env, "prepare_prebuilt", prebuild)
    # Exercise the actual case factory so signature changes break this test.
    monkeypatch.setattr(JITFunction, "compile", fake_compile)
    for operation in ("get", "put"):
        monkeypatch.setattr(sys, "argv", [str(script), str(tmp_path), f"--operation={operation}"])
        main()
    assert len(calls) == 7
    assert [args for args, kwargs in calls if kwargs.get("failure")] == [(256, "defer", "get")]
    expected = {f"tile-{op}-defer-{size}" for op in ("get", "put") for size in (256, 4096, 65536)}
    expected.add("failure-get-defer-256")
    assert {path.name for path in tmp_path.iterdir()} == expected
    manifests = {path.relative_to(tmp_path) for path in tmp_path.rglob("binary_manifest.json")}
    assert manifests == {
        Path(case) / entry / "binary_manifest.json"
        for case in expected
        for entry in ("fill_all", "transfer_all", "readback_all")
    }


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
