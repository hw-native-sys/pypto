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
from tests.ci.suites import SuiteSpec  # noqa: E402
from tests.lint import check_ci_suite_coverage as coverage_gate  # noqa: E402


def _write(path: Path, body: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(body, encoding="utf-8")


def _synthetic_suites() -> dict[str, SuiteSpec]:
    return {
        "ut-host": SuiteSpec(name="ut-host", tier="pr", platform="host", targets=("tests/ut",)),
        "ut-supp": SuiteSpec(
            name="ut-supp",
            tier="pr",
            platform="host",
            targets=("tests/ut",),
            is_supplementary=True,
        ),
        "st-a2a3": SuiteSpec(name="st-a2a3", tier="pr", platform="a2a3", targets=("tests/st/runtime",)),
        "st-a5": SuiteSpec(
            name="st-a5",
            tier="pr",
            platform="a5",
            targets=("tests/st/runtime/test_scheduled_a5.py",),
        ),
    }


def test_real_repository_passes_ci_suite_coverage_gate() -> None:
    errors = coverage_gate.check_suite_coverage(ROOT)
    assert errors == []


def test_coverage_gate_rejects_orphans_a5_omissions_bad_markers_duplicates_and_stale_baseline(
    tmp_path: Path,
) -> None:
    suites = _synthetic_suites()
    _write(tmp_path / "tests/ut/test_ok.py", "def test_ok():\n    assert True\n")
    _write(
        tmp_path / "tests/st/runtime/test_scheduled_a5.py",
        "import pytest\n\n@pytest.mark.platforms('a2a3', 'a5')\ndef test_both():\n    pass\n",
    )
    assert coverage_gate.check_suite_coverage(tmp_path, suites=suites, baseline=frozenset()) == []

    # (a) Unscheduled orphan test file outside suite targets.
    orphan = tmp_path / "tests/other/test_orphan.py"
    _write(orphan, "def test_orphan():\n    pass\n")
    errs = coverage_gate.check_suite_coverage(tmp_path, suites=suites, baseline=frozenset())
    assert any("tests/other/test_orphan.py::test_orphan@host: unscheduled" in e for e in errs)
    orphan.unlink()

    # (b) A5-marked test omitted from A5 suites.
    a5_gap = tmp_path / "tests/st/runtime/test_omitted_a5.py"
    _write(
        a5_gap,
        "import pytest\n\n@pytest.mark.platforms('a2a3', 'a5')\ndef test_missing_a5():\n    pass\n",
    )
    errs = coverage_gate.check_suite_coverage(tmp_path, suites=suites, baseline=frozenset())
    assert any("test_omitted_a5.py::test_missing_a5@a5: unscheduled" in e for e in errs)
    a5_gap.unlink()

    # (c) Invalid @pytest.mark.ci_unscheduled (missing reason, and quarantine missing issue).
    bad_mark = tmp_path / "tests/st/runtime/test_bad_unscheduled.py"
    _write(
        bad_mark,
        "import pytest\n\n"
        "@pytest.mark.platforms('a5')\n"
        "@pytest.mark.ci_unscheduled(tier='manual')\n"
        "def test_no_reason():\n    pass\n\n"
        "@pytest.mark.platforms('a5')\n"
        "@pytest.mark.ci_unscheduled(tier='quarantine', reason='flaky on silicon')\n"
        "def test_no_issue():\n    pass\n",
    )
    errs = coverage_gate.check_suite_coverage(tmp_path, suites=suites, baseline=frozenset())
    assert any("requires a non-empty reason=..." in e for e in errs)
    assert any("requires a non-empty issue=..." in e for e in errs)
    bad_mark.unlink()

    # (d) Duplicate scheduling across two same-tier non-supplementary suites.
    dup_suites = {
        **suites,
        "st-a2a3-dup": SuiteSpec(name="st-a2a3-dup", tier="pr", platform="a2a3", targets=("tests/st",)),
    }
    errs = coverage_gate.check_suite_coverage(tmp_path, suites=dup_suites, baseline=frozenset())
    assert any("duplicate scheduling across 'pr' suites: st-a2a3, st-a2a3-dup" in e for e in errs)

    # (e) Stale entry in LEGACY_UNSCHEDULED_BASELINE (shrinking-only enforcement).
    stale_baseline = frozenset({"tests/st/runtime/test_scheduled_a5.py::test_both@a5"})
    errs = coverage_gate.check_suite_coverage(tmp_path, suites=suites, baseline=stale_baseline)
    assert any("stale entry in LEGACY_UNSCHEDULED_BASELINE" in e for e in errs)


def test_suite_and_model_drivers_list_and_dry_run(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    assert run_suite.main(["--list"]) == 0
    listed = capsys.readouterr().out
    assert "st-a2a3-shard-a" in listed and "st-a5-onboard" in listed

    assert (
        run_suite.main(["--suite", "st-a5-onboard", "--output-dir", str(tmp_path / "a5"), "--dry-run"]) == 0
    )
    plan = json.loads(capsys.readouterr().out)
    assert [step["stage"] for step in plan["commands"]] == ["prebuild", "prepare", "execute"]
    assert "--device-workers=4" in plan["commands"][-1]["cmd"]

    assert run_pypto_lib_models.main(["--output-dir", str(tmp_path / "models"), "--dry-run"]) == 0
    model_plan = json.loads(capsys.readouterr().out)
    assert len(model_plan["models"]) == 6
    assert any(m["devices"] == 2 and "--device-num 2" in m["shell"] for m in model_plan["models"])

    # Verify `# ci: devices=N` header mismatch detection when pypto-lib checkout is present.
    fake_lib = tmp_path / "pypto-lib"
    _write(fake_lib / "models/qwen3_14b/decode_fwd.py", "# ci: devices=4\nprint('hi')\n")
    with pytest.raises(ValueError, match="declares '# ci: devices=4'"):
        run_pypto_lib_models.main(["--pypto-lib-dir", str(fake_lib), "--dry-run"])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
