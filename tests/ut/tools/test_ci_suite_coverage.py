# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Unit tests for declarative CI suites, suite drivers, and static CI coverage gate."""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.ci import run_pypto_lib_models, run_suite  # noqa: E402
from tests.ci.suites import SUITES, SuiteSpec  # noqa: E402
from tests.lint import check_ci_suite_coverage as coverage_gate  # noqa: E402


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _synthetic_suites() -> dict[str, SuiteSpec]:
    return {
        "ut-host": SuiteSpec(name="ut-host", tier="pr", platform="host", targets=("tests/ut",)),
        "ut-supp": SuiteSpec(
            name="ut-supp", tier="pr", platform="host", targets=("tests/ut",), is_supplementary=True
        ),
        "st-a2a3": SuiteSpec(name="st-a2a3", tier="pr", platform="a2a3", targets=("tests/st/runtime",)),
        "st-a5": SuiteSpec(
            name="st-a5", tier="pr", platform="a5", targets=("tests/st/runtime/test_scheduled_a5.py",)
        ),
    }


def test_real_repository_passes_ci_suite_coverage_gate() -> None:
    assert coverage_gate.check_suite_coverage(ROOT) == []


def test_coverage_gate_validates_orphans_platform_params_dimensions_and_row_exemptions(
    tmp_path: Path,
) -> None:
    suites = _synthetic_suites()
    _write(tmp_path / "tests/ut/test_ok.py", "def test_ok():\n    assert True\n")
    _write(
        tmp_path / "tests/st/runtime/test_scheduled_a5.py",
        "import pytest\n\n"
        "@pytest.mark.parametrize('mode', ['a', 'b'])\n"
        "@st.cases(pytest.param(1, marks=pytest.mark.platforms('a5')))\n"
        "def test_intersected_dims(mode):\n    pass\n",
    )
    # Multi-dimension intersection: unmarked `mode` x A5-only `cases` yields only A5 obligation.
    st_a5_only_suites = {k: v for k, v in suites.items() if k != "st-a2a3"}
    assert coverage_gate.check_suite_coverage(tmp_path, suites=st_a5_only_suites, baseline=frozenset()) == []

    # Named platform parameter list (`_A5_PLATFORMS`) and param-mark typo detection.
    param_file = tmp_path / "tests/st/runtime/test_param_plats.py"
    _write(
        param_file,
        "import pytest\n"
        "_A5_PLATFORMS = [pytest.param('a5sim'), pytest.param('a5')]\n"
        "@pytest.mark.parametrize('platform', _A5_PLATFORMS)\n"
        "def test_named_a5(platform):\n    pass\n"
        "@st.cases(pytest.param(1, marks=pytest.mark.platforms('a5smi')))\n"
        "def test_typo():\n    pass\n"
        "@st.cases(\n"
        "    pytest.param(1, marks=[pytest.mark.platforms('a5'), "
        "pytest.mark.ci_unscheduled(tier='manual', reason='one row')]),\n"
        "    pytest.param(2, marks=pytest.mark.platforms('a5')),\n"
        ")\n"
        "def test_partial_row_exemption():\n    pass\n"
        "@pytest.mark.parametrize('platform', dynamic_platforms())\n"
        "def test_dynamic_plat(platform):\n    pass\n",
    )
    errs = coverage_gate.check_suite_coverage(tmp_path, suites=suites, baseline=frozenset())
    assert any("test_param_plats.py::test_named_a5@a5: unscheduled" in e for e in errs)
    assert any("unknown platform(s) ['a5smi']" in e for e in errs)
    assert any("test_param_plats.py::test_partial_row_exemption@a5: unscheduled" in e for e in errs)
    assert any("unresolvable platform expression 'dynamic_platforms()'" in e for e in errs)
    param_file.unlink()

    # Duplicate scheduling and stale baseline checks.
    dup_suites = {
        **st_a5_only_suites,
        "st-a5-dup": SuiteSpec(name="st-a5-dup", tier="pr", platform="a5", targets=("tests/st",)),
    }
    errs = coverage_gate.check_suite_coverage(tmp_path, suites=dup_suites, baseline=frozenset())
    assert any("duplicate scheduling across 'pr' suites: st-a5, st-a5-dup" in e for e in errs)
    stale = frozenset({"tests/st/runtime/test_scheduled_a5.py::test_intersected_dims@a5"})
    errs = coverage_gate.check_suite_coverage(
        tmp_path, suites=st_a5_only_suites, baseline=stale, max_baseline_count=0
    )
    assert any("stale entry in LEGACY_UNSCHEDULED_BASELINE" in e for e in errs)
    assert any("LEGACY_UNSCHEDULED_BASELINE grew to 1 entries (max: 0)" in e for e in errs)


def test_suite_and_model_drivers_list_dry_run_and_device_validation(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    assert run_suite.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert "st-a2a3-isolated" in listed and "st-a2a3-torch-npu" in listed
    assert (
        SUITES["st-a2a3-isolated"].forked is True and SUITES["st-a2a3-isolated"].requires_torch_npu is False
    )
    assert (
        SUITES["st-a2a3-torch-npu"].forked is True and SUITES["st-a2a3-torch-npu"].requires_torch_npu is True
    )

    with pytest.raises(ValueError, match="--task-submit-device must not be empty"):
        run_suite.build_suite_plan(SUITES["st-a2a3-isolated"], tmp_path / "iso", task_submit_device="  ")

    assert (
        run_suite.main(["--suite", "st-a5-onboard", "--output-dir", str(tmp_path / "a5"), "--dry-run"]) == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert [step["stage"] for step in plan["commands"]] == ["prebuild", "prepare", "execute"]

    assert run_pypto_lib_models.main(["--output-dir", str(tmp_path / "models"), "--dry-run"]) == 0
    model_plan = json.loads(capsys.readouterr().out)
    assert len(model_plan["models"]) == 6
    fake_lib = tmp_path / "pypto-lib"
    _write(fake_lib / "models/qwen3_14b/decode_fwd.py", "# ci: devices=4\nprint('hi')\n")
    with pytest.raises(ValueError, match="declares '# ci: devices=4'"):
        run_pypto_lib_models.main(["--pypto-lib-dir", str(fake_lib), "--dry-run"])
