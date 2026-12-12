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


def test_prepare_from_empty_directory_includes_failure_artifacts(tmp_path, monkeypatch):
    script = Path(__file__).resolve().parents[2] / "scripts/prepare_rdma_onboard.py"
    main = runpy.run_path(str(script))["main"]
    calls = []

    class Entry:
        def __init__(self, name):
            self.__name__ = name

        def compile(self, *, config):
            return SimpleNamespace(output_dir=config.save_kernels_dir)

    def programs(nbytes, completion, operation, layer, failure=False):
        calls.append((operation, nbytes, completion, layer, failure))
        return [Entry(name) for name in ("fill_all", "transfer_all", "readback_all")]

    def prebuild(directory, platform, kind):
        assert platform == "a2a3"
        assert kind == env["BuildKind"].DISTRIBUTED
        directory = Path(directory)
        directory.mkdir(parents=True)
        (directory / "binary_manifest.json").write_text("{}")

    env = main.__globals__
    monkeypatch.setitem(sys.modules, "_rdma_onboard_case", SimpleNamespace())
    monkeypatch.setitem(env, "prepare_prebuilt", prebuild)
    monkeypatch.setattr(
        env["importlib"].util,
        "spec_from_file_location",
        lambda *args: SimpleNamespace(
            name="_rdma_onboard_case", loader=SimpleNamespace(exec_module=lambda module: None)
        ),
    )
    monkeypatch.setattr(
        env["importlib"].util, "module_from_spec", lambda spec: SimpleNamespace(_programs=programs)
    )
    for operation in ("get", "put"):
        monkeypatch.setattr(sys, "argv", [str(script), str(tmp_path), f"--operation={operation}"])
        main()
    assert len(calls) == 7
    assert [call for call in calls if call[-1]] == [("get", 256, "defer", "tile", True)]
    expected = {f"tile-{op}-defer-{size}" for op in ("get", "put") for size in (256, 4096, 65536)}
    expected.add("failure-get-defer-256")
    assert {path.name for path in tmp_path.iterdir()} == expected
    assert len(list(tmp_path.rglob("binary_manifest.json"))) == 21


if __name__ == "__main__":
    import pytest

    pytest.main([__file__, "-v"])
