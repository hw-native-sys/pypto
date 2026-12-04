# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Contract tests for the backend boundary gate's command-line entry point."""

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
CHECK = ROOT / "tests/lint/check_backend_boundaries.py"
HANDLER = Path("include/pypto/backend/common/backend_handler.h")


def _run(root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECK), "--root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )


def _write(root: Path, path: str | Path, text: str) -> None:
    destination = root / path
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")


@pytest.fixture
def synthetic_root(tmp_path: Path) -> Path:
    _write(tmp_path, HANDLER, (ROOT / HANDLER).read_text(encoding="utf-8"))
    return tmp_path


def test_real_repository_passes():
    result = _run(ROOT)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("edit", "diagnostic"),
    [
        ("virtual void NewCapability() const = 0;", "new virtual method NewCapability"),
        ("virtual void GetPtoTargetArch(int) const = 0;", "duplicate virtual method GetPtoTargetArch"),
        ("", "stale frozen method GetPtoTargetArch"),
    ],
)
def test_rule_a_rejects_virtual_interface_changes(synthetic_root, edit, diagnostic):
    path = synthetic_root / HANDLER
    current = path.read_text(encoding="utf-8")
    declaration = "[[nodiscard]] virtual std::string GetPtoTargetArch() const = 0;"
    changed = current.replace(declaration, f"{declaration}\n  {edit}" if edit else "// " + declaration)
    path.write_text(changed, encoding="utf-8")
    result = _run(synthetic_root)
    assert result.returncode == 1
    assert f"Rule A: {diagnostic}" in result.stderr


def test_rule_b_checks_nested_common_files_and_exact_factory_exceptions(synthetic_root):
    _write(
        synthetic_root,
        "src/backend/common/backend.cpp",
        '#include "pypto/backend/910/backend_910.h"\n'
        '#include "pypto/backend/950/backend_950.h"\n'
        '#include "pypto/backend/910/backend_910_handler.h"\n',
    )
    _write(
        synthetic_root,
        "src/backend/common/detail/helper.cpp",
        '# include <pypto/backend/950/backend_950.h>\n// #include "pypto/backend/ascend/comment_only.h"\n',
    )
    _write(
        synthetic_root,
        "include/pypto/backend/common/backend.h",
        '#include "pypto/backend/ascend/ascend_target_spec.h"\n'
        "struct AscendTargetSpec;\n"
        "// AscendKernelAbi was mentioned in a comment.\n",
    )
    result = _run(synthetic_root)
    assert result.returncode == 1
    rule_b = [line for line in result.stderr.splitlines() if "Rule B" in line]
    assert len(rule_b) == 4
    assert any(
        "backend.cpp: Rule B: architecture include pypto/backend/910/backend_910_handler.h" in line
        for line in rule_b
    )
    assert any(
        "helper.cpp: Rule B: architecture include pypto/backend/950/backend_950.h" in line for line in rule_b
    )
    assert any(
        "backend.h: Rule B: architecture include pypto/backend/ascend/ascend_target_spec.h" in line
        for line in rule_b
    )
    assert any("backend.h: Rule B: Ascend-specific identifier AscendTargetSpec" in line for line in rule_b)


def test_rule_c_counts_new_and_stale_uses_and_ignores_exclusions(synthetic_root):
    _write(
        synthetic_root,
        "src/backend/common/backend.cpp",
        '// case BackendType::Ascend910:\nconst auto* example = R"(handler->GetPtoTargetArch() == "a5")";\n',
    )
    _write(
        synthetic_root,
        "python/pypto/backend/pto_backend.py",
        "# handler.get_pto_target_arch() != 'a2a3'\n"
        "example = \"handler.get_pto_target_arch() != 'a5'\"\n"
        "a = 'a5' != handler.get_pto_target_arch()\n"
        "b = (handler.get_pto_target_arch()\n    == 'a2a3')\n",
    )
    source = 'if ("a2a3" == ctx->GetBackendHandler()->GetPtoTargetArch()) use(BackendType :: Ascend910B);\n'
    _write(synthetic_root, "include/pypto/wrapper.hpp", source)
    _write(synthetic_root, "include/pypto/backend/ascend/detail.hpp", source)
    _write(synthetic_root, "src/backend/ascend/pto_ops_sample.cpp", source)
    _write(synthetic_root, "src/backend/910/target.cpp", source)
    _write(synthetic_root, "src/backend/950/target.cpp", source)
    _write(synthetic_root, "python/bindings/modules/backend.cpp", source)
    result = _run(synthetic_root)
    stderr = result.stderr
    assert result.returncode == 1
    assert (
        "backend.cpp: Rule C: expected 0 target comparisons and 4 BackendType references, found 0 and 0"
        in stderr
    )
    assert (
        "pto_backend.py: Rule C: expected 0 target comparisons and 0 BackendType references, found 2 and 0"
        in stderr
    )
    assert (
        "wrapper.hpp: Rule C: expected 0 target comparisons and 0 BackendType references, found 1 and 1"
        in stderr
    )
    assert (
        "pto_ops_sample.cpp: Rule C: expected 0 target comparisons and 0 BackendType "
        "references, found 1 and 1" in stderr
    )
    assert "detail.hpp" not in stderr
    assert "target.cpp" not in stderr
    assert "python/bindings/modules/backend.cpp" not in stderr


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
