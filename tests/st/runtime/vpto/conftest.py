# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Device preflight and independent artifact directories for VF acceptance tests."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from pypto.runtime import ChipWorker

_VPTO_DIR = Path(__file__).resolve().parent


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption("--lanes", nargs="+", type=int, help="Explicit VPTO interleave lane counts")


def _has_explicit_cli_device(config: pytest.Config) -> bool:
    raw_args = tuple(getattr(getattr(config, "invocation_params", None), "args", ()) or ())
    return any(arg == "--device" or arg.startswith("--device=") for arg in raw_args)


def _parse_vpto_device_spec(raw: str | int, *, source: str) -> list[int]:
    text = str(raw).strip()
    if not text:
        raise pytest.UsageError(f"{source} must not be empty")
    devices: list[int] = []
    for raw_token in text.split(","):
        token = raw_token.strip()
        if not token:
            continue
        try:
            if "-" in token and not token.startswith("-"):
                start_str, end_str = token.split("-", 1)
                start, end = int(start_str), int(end_str)
                if start < 0 or end < start:
                    raise pytest.UsageError(f"Invalid device range in {source}: {token!r}")
                devices.extend(range(start, end + 1))
            else:
                dev = int(token)
                if dev < 0:
                    raise pytest.UsageError(f"{source} requires nonnegative device IDs, got {token!r}")
                devices.append(dev)
        except ValueError:
            raise pytest.UsageError(f"Invalid device ID in {source}: {token!r}") from None
    if not devices:
        raise pytest.UsageError(f"{source} yielded no device IDs: {raw!r}")
    return list(dict.fromkeys(devices))


def _set_config_device(config: object, value: str) -> None:
    opt = getattr(config, "option", None)
    if opt is not None:
        opt.device = value


def _reconcile_vpto_onboard_device(
    config: pytest.Config, *, fallback_devices: list[int] | None = None
) -> int:
    """Resolve and synchronize ``--device`` and ``PYPTO_VPTO_DEVICE_ID`` for VPTO onboard runs."""
    if config.getoption("--device-workers"):
        if fallback_devices:
            return fallback_devices[0]
        return _parse_vpto_device_spec(config.getoption("--device"), source="--device")[0]

    raw_vpto = os.environ.get("PYPTO_VPTO_DEVICE_ID", "").strip()
    vpto_device: int | None = None
    if raw_vpto:
        try:
            vpto_device = int(raw_vpto)
        except ValueError:
            raise pytest.UsageError(
                f"PYPTO_VPTO_DEVICE_ID must be a nonnegative integer, got {raw_vpto!r}"
            ) from None
        if vpto_device < 0:
            raise pytest.UsageError(f"PYPTO_VPTO_DEVICE_ID must be a nonnegative integer, got {raw_vpto!r}")

    if _has_explicit_cli_device(config):
        cli_devices = _parse_vpto_device_spec(config.getoption("--device"), source="--device")
        if vpto_device is not None and (len(cli_devices) != 1 or cli_devices[0] != vpto_device):
            raise pytest.UsageError(
                f"Conflicting VPTO device selection: --device={config.getoption('--device')!r} "
                f"vs PYPTO_VPTO_DEVICE_ID={raw_vpto!r}"
            )
        return cli_devices[0]

    if vpto_device is not None:
        _set_config_device(config, str(vpto_device))
        return vpto_device

    raw_task_device = os.environ.get("TASK_DEVICE", "").strip()
    if raw_task_device:
        task_devices = _parse_vpto_device_spec(raw_task_device, source="TASK_DEVICE")
        _set_config_device(config, str(task_devices[0]))
        return task_devices[0]

    raw_device = config.getoption("--device")
    if raw_device is None:
        return fallback_devices[0] if fallback_devices else 0
    return _parse_vpto_device_spec(raw_device, source="--device")[0]


def _item_in_vpto_tree(item: pytest.Item) -> bool:
    raw_path = getattr(item, "path", None) or getattr(item, "fspath", None)
    if raw_path is None:
        return False
    resolved = Path(str(raw_path)).resolve()
    return resolved == _VPTO_DIR or _VPTO_DIR in resolved.parents


@pytest.hookimpl(tryfirst=True)
def pytest_collection_finish(session: pytest.Session) -> None:
    """Synchronize ``--device`` before the ST harness builds its session device pool."""
    if os.environ.get("PYPTO_RUN_VPTO_ONBOARD") != "1":
        return
    if getattr(session.config.option, "collectonly", False) or session.config.getoption("--codegen-only"):
        return
    if not hasattr(session.config, "workerinput") and getattr(session.config.option, "dist", "no") not in (
        None,
        "no",
    ):
        return
    if not any(_item_in_vpto_tree(item) for item in session.items):
        return
    _reconcile_vpto_onboard_device(session.config)


@pytest.fixture(scope="session")
def vpto_onboard_session(request: pytest.FixtureRequest, device_ids: list[int]) -> Path | None:
    if os.environ.get("PYPTO_RUN_VPTO_ONBOARD") != "1" or getattr(
        getattr(request.config, "option", None), "codegen_only", False
    ):
        return None
    output = Path(
        os.environ.get(
            "PYPTO_VPTO_RUNTIME_OUTPUT", Path(__file__).resolve().parents[4] / "build/vpto-onboard"
        )
    ).resolve()
    device = _reconcile_vpto_onboard_device(request.config, fallback_devices=device_ids)
    if request.config.getoption("--device-workers"):
        output = output / f"card-{device}"
    env = pytest.MonkeyPatch()
    env.setenv("PYPTO_VPTO_DEVICE_ID", str(device))
    request.addfinalizer(env.undo)
    assert device >= 0, "VF acceptance requires an explicit nonnegative device ID"
    output.mkdir(parents=True, exist_ok=True)
    # Probe in a bounded child so the pytest parent never retains an NPU context.
    probe = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).with_name("device_probe.py")),
            str(device),
        ],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    (output / "device.txt").write_text(f"device_id={device}\n{probe.stdout}\n{probe.stderr}")
    assert probe.returncode == 0, f"Cannot probe VF device {device}: {probe.stdout}\n{probe.stderr}"
    names = [
        line.removeprefix("VPTO_DEVICE_NAME=")
        for line in probe.stdout.splitlines()
        if line.startswith("VPTO_DEVICE_NAME=")
    ]
    assert len(names) == 1 and names[0].startswith("Ascend950"), (
        f"VF acceptance requires an A5 (Ascend950) device; device {device} reported {names}"
    )
    return output


@pytest.fixture(autouse=True)
def vpto_test_output(
    request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch, vpto_onboard_session: Path | None
) -> None:
    if vpto_onboard_session is not None:
        # Several cases compile into 'original' and relocate it. Sharing that
        # directory would make a suite run reuse or overwrite another case's evidence.
        output = tempfile.mkdtemp(prefix=f"{request.node.name}-", dir=vpto_onboard_session)
        monkeypatch.setenv("PYPTO_VPTO_RUNTIME_OUTPUT", output)


@pytest.fixture
def vpto_worker(case_run, test_config):
    """Keep one worker alive while a Stage 1 artifact is exercised with changing arguments."""
    case_run.assert_passed()
    if test_config.codegen_only:
        yield None
        return
    with ChipWorker(config=test_config, runtime=case_run.compiled.runtime_name) as worker:
        yield worker
