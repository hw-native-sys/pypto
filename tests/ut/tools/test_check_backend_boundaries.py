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


def test_real_repository_passes():
    result = _run(ROOT)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize(
    ("path", "declaration"),
    [
        (HANDLER, ""),
        ("include/pypto/backend/common/backend.h", "class BackendHandler;"),
        ("include/pypto/ir/transforms/pass_context.h", "int GetHandler();"),
        ("python/bindings/modules/backend.cpp", "auto handler = GetHandler();"),
        ("python/pypto/backend/pto_backend.py", "handler = _backend_core.get_handler()"),
        ("python/pypto/backend/pto_backend.py", 'example = f"{_backend_core.get_handler()}"'),
        ("python/pypto/backend/pto_backend.py", 'example = f"{x:{_backend_core.get_handler()}}"'),
    ],
)
def test_rule_a_rejects_retired_handler(tmp_path, path, declaration):
    _write(tmp_path, path, declaration)
    result = _run(tmp_path)
    assert result.returncode == 1
    assert f"{path}: Rule A: retired handler" in result.stderr


def test_rule_a_ignores_comments_and_strings(tmp_path):
    _write(
        tmp_path,
        "python/pypto/backend/pto_backend.py",
        '# _backend_core.get_handler()\nexample = "_backend_core.get_handler()"\n'
        'status = f"get_handler status: {value}"\n'
        "example = rf\"{str('get_handler')}\"\n",
    )
    _write(
        tmp_path,
        "src/backend/ascend/helper.cpp",
        '// class BackendHandler;\nconst auto* example = R"(GetHandler())";\n',
    )
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("prefix", ["R", "u8R", "uR", "UR", "LR"])
def test_rule_a_ignores_cpp_raw_strings_and_trailing_comments(tmp_path, prefix):
    _write(
        tmp_path,
        "src/backend/ascend/helper.cpp",
        f'auto s = {prefix}"x(a"b)x"; // GetHandler\n'
        f'auto t = {prefix}"1234567890abcdef(a" // GetHandler\n'
        '/* GetHandler */ )wrong" GetHandler)1234567890abcdef"; /* GetHandler */\n',
    )
    result = _run(tmp_path)
    assert result.returncode == 0, result.stderr


def test_rule_a_keeps_code_after_cpp_identifier_ending_in_r(tmp_path):
    path = "src/backend/ascend/helper.cpp"
    _write(tmp_path, path, 'auto s = fooR"(a";\nGetHandler();\n// )"\n')
    result = _run(tmp_path)
    assert result.returncode == 1
    assert f"{path}: Rule A: retired handler" in result.stderr


@pytest.mark.parametrize("base", ["src", "include/pypto"])
@pytest.mark.parametrize("arch", ["910", "950"])
def test_rule_b_rejects_old_layout(tmp_path, base, arch):
    _write(tmp_path, f"{base}/backend/{arch}/nested/file.txt", "")
    assert "Rule B: architecture files belong under backend/ascend/" in _run(tmp_path).stderr


def test_rule_b_checks_nested_common_files_and_factory_includes(tmp_path):
    _write(
        tmp_path,
        "src/backend/common/backend.cpp",
        '#include "pypto/backend/ascend/910/backend_910.h"\n'
        '#include "pypto/backend/ascend/950/backend_950.h"\n'
        '#include "src/backend/ascend/isa_macro_resources.h"\n',
    )
    _write(
        tmp_path,
        "src/backend/common/detail/helper.cpp",
        "# include <pypto/backend/ascend/950/backend_950.h>\n"
        '// #include "pypto/backend/ascend/comment_only.h"\n',
    )
    _write(
        tmp_path,
        "include/pypto/backend/common/backend.h",
        '#include "pypto/backend/ascend/ascend_target_spec.h"\n'
        "struct AscendTargetSpec;\n"
        "// AscendKernelAbi was mentioned in a comment.\n",
    )
    result = _run(tmp_path)
    assert result.returncode == 1
    rule_b = [line for line in result.stderr.splitlines() if "Rule B" in line]
    assert len(rule_b) == 6
    assert any(
        "backend.cpp: Rule B: architecture include src/backend/ascend/isa_macro_resources.h" in line
        for line in rule_b
    )
    assert any(
        "helper.cpp: Rule B: architecture include pypto/backend/ascend/950/backend_950.h" in line
        for line in rule_b
    )
    assert any(
        "backend.h: Rule B: architecture include pypto/backend/ascend/ascend_target_spec.h" in line
        for line in rule_b
    )
    assert any("backend.h: Rule B: Ascend-specific identifier AscendTargetSpec" in line for line in rule_b)


@pytest.mark.parametrize("path", ["include/pypto/backend/common/capability.h", "src/ir/verifier/new.cpp"])
def test_rule_b_rejects_architecture_ids_in_neutral_code(tmp_path, path):
    _write(tmp_path, path, 'constexpr auto id = "ascend.async";')
    assert "Rule B: Ascend capability ID ascend.async" in _run(tmp_path).stderr


def test_rule_c_counts_forbidden_uses_and_ignores_exclusions(tmp_path):
    _write(
        tmp_path,
        "src/backend/common/backend.cpp",
        "// case BackendType::Ascend910:\n"
        "auto type = BackendType::Ascend950;\n"
        'const auto* example = R"(handler->GetPtoTargetArch() == "a5")";\n',
    )
    _write(
        tmp_path,
        "python/pypto/backend/pto_backend.py",
        "# handler.get_pto_target_arch() != 'a2a3'\n"
        "example = \"handler.get_pto_target_arch() != 'a5'\"\n"
        "a = 'a5' != target.get_target_name()\n"
        "b = (handler.get_pto_target_arch()\n    == 'a2a3')\n",
    )
    source = 'if ("a2a3" == ctx->GetBackend()->GetTargetName()) use(BackendType :: Ascend910B);\n'
    _write(tmp_path, "include/pypto/wrapper.hpp", source)
    _write(tmp_path, "include/pypto/backend/ascend/detail.hpp", source)
    _write(tmp_path, "src/backend/ascend/pto_ops_sample.cpp", source)
    _write(tmp_path, "src/backend/ascend/910/target.cpp", source)
    _write(tmp_path, "src/backend/ascend/950/target.cpp", source)
    _write(tmp_path, "python/bindings/modules/backend.cpp", source)
    result = _run(tmp_path)
    stderr = result.stderr
    assert result.returncode == 1
    assert (
        "backend.cpp: Rule C: expected 0 target comparisons and 0 BackendType references, found 0 and 1"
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


def test_rule_c_counts_nested_fstring_expression_once(tmp_path):
    path = "python/pypto/backend/pto_backend.py"
    _write(tmp_path, path, '''example = f"""{f'{target.get_target_name() == "a5"}'}"""\n''')
    result = _run(tmp_path)
    assert result.returncode == 1
    assert f"{path}: Rule C: expected 0 target comparisons and 0 BackendType references, found 1 and 0" in (
        result.stderr
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
