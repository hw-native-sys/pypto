# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import runpy
from pathlib import Path

import pytest
from pypto.runtime import DistributedDeployment


@pytest.mark.parametrize(
    ("placement", "local", "remote"),
    [
        (["--local-devices", "4,5"], (4, 5), {}),
        (["--remote", "192.0.2.20=4,5"], (), {"192.0.2.20": (4, 5)}),
        (
            ["--local-devices", "4", "--remote-host", "192.0.2.20", "--remote-devices", "4"],
            (4,),
            {"192.0.2.20": (4,)},
        ),
        (
            ["--remote", "192.0.2.30=5", "--remote", "192.0.2.20=4"],
            (),
            {"192.0.2.30": (5,), "192.0.2.20": (4,)},
        ),
    ],
)
def test_dspark_cli_passes_ordered_placement_to_replay(monkeypatch, tmp_path, placement, local, remote):
    script = Path(__file__).resolve().parents[3] / "examples/runtime/dspark_moe_deployment.py"
    main = runpy.run_path(str(script))["main"]
    calls = []

    def replay(
        lib_root: Path, deployment: DistributedDeployment, model_args: list[str], *, check_artifact: bool
    ):
        assert lib_root == tmp_path
        assert model_args == ["--runtime-dir", "ep4"]
        assert not check_artifact
        calls.append(
            (deployment.controller_host, deployment.local_device_ids, list(deployment.remote_devices.items()))
        )

    monkeypatch.setitem(main.__globals__, "run_moe_replay", replay)
    argv = ["--lib-root", str(tmp_path)]
    if remote:
        argv.extend(("--local-host", "192.0.2.10"))
    main([*argv, *placement, "--", "--runtime-dir", "ep4"])
    host = "192.0.2.10" if remote else "127.0.0.1"
    assert calls == [(host, local, list(remote.items()))]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
