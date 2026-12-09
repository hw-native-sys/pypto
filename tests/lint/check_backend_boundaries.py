# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Enforce the common backend boundary and ratchet existing target dispatch."""

import argparse
import ast
import io
import re
import sys
import tokenize
from collections.abc import Iterator
from pathlib import Path

from _cpp_text import CPP_RAW_STRING_START, strip_cpp_comments

BACKEND_HEADER = "include/pypto/backend/common/backend.h"
HANDLER_HEADER = "include/pypto/backend/common/backend_handler.h"
RETIRED_HANDLER = re.compile(r"\b(?:BackendHandler|GetHandler|get_handler)\b")
COMMON_PREFIXES = ("include/pypto/backend/common/", "src/backend/common/")
ARCH_PREFIXES = ("include/pypto/backend/ascend/", "src/backend/ascend/", "python/pypto/backend/ascend/")
IR_PREFIXES = ("include/pypto/ir/", "src/ir/")
CAPABILITY_VERIFIER = {
    "include/pypto/ir/verifier/backend_capabilities.h",
    "src/ir/verifier/verify_backend_capabilities.cpp",
}
COMMON_HEADERS = {
    BACKEND_HEADER,
    "include/pypto/backend/common/capability.h",
    "include/pypto/backend/common/op_rules.h",
    "include/pypto/backend/common/backend_registry.h",
    "include/pypto/backend/common/lowering_options.h",
}
ASCEND_IDENTIFIERS = re.compile(
    r"\b(?:Ascend910|Ascend950|AscendTargetSpec|AscendKernelAbi|Ascend910Handler|Ascend950Handler|"
    r"AscendMemorySpec|AscendL0Spec|AscendL0CostModel|AscendCrossCoreSpec|AscendSimtSpec|"
    r"AscendRegSpec|AscendUrmaSpec|AscendMxSpec|AscendBufferIrSpec|AscendLocalSoftwarePipelineSpec|"
    r"AscendCastSpec|AscendFixpipeSpec|AscendFlatGatherSpec|AscendPtoTarget|pto_target_arch|extra_ptoas_flags|L0CostModel|SimtLimits|TcvtAdjacency)\b"
)

CPP_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inc", ".inl", ".ipp", ".tcc"}
PYTHON_SUFFIXES = {".py", ".pyi"}
ARCH_INCLUDE = re.compile(
    r'^\s*#\s*include\s*["<]((?:pypto|src)/backend/(?:ascend|910|950)/[^">\n]+)[">]',
    re.M,
)
BACKEND_TYPE = re.compile(r"\bBackendType\s*::\s*Ascend(?:910B?|950)\b")

# Keep architecture literals visible to the comparison matcher and mask other
# literals so examples, document strings and generated code are not counted.
CPP_LITERAL = re.compile(
    rf'{CPP_RAW_STRING_START.pattern}.*?\)(?P=delimiter)"|"(?:\\.|[^"\\])*"|'
    r"'(?:\\.|[^'\\\n])'",
    re.DOTALL,
)
ARCH_LITERAL = re.compile(r"""(?:[rRuU])?(?P<quote>['"]{1,3})(?P<arch>a5|a2a3)(?P=quote)""")
FSTRING_TEXT = {getattr(tokenize, name, None) for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END")}
ARCH_CALL = r"\b(?:GetPtoTargetArch|get_pto_target_arch|GetTargetName|get_target_name)\s*\(\s*\)"
COMPARISON = r"(?:==|!=|<=|>=|<|>|\bis(?:\s+not)?\b)"
RECEIVER = r"(?:\b[\w:]+(?:\s*\((?:[^();{}\n]|\([^();{}\n]*\))*\))?\s*(?:->|\.|::)\s*)*"
FORWARD_COMPARISON = re.compile(rf'{ARCH_CALL}\s*\)*\s*{COMPARISON}\s*\(*\s*"(?:a5|a2a3)"')
REVERSE_COMPARISON = re.compile(rf'"(?:a5|a2a3)"\s*\)*\s*{COMPARISON}\s*\(*\s*{RECEIVER}{ARCH_CALL}')


def _cpp_code(text: str) -> str:
    return CPP_LITERAL.sub(lambda match: match[0] if ARCH_LITERAL.fullmatch(match[0]) else " @ ", text)


def _fstring_values(node: ast.expr | None) -> Iterator[ast.expr]:
    if isinstance(node, ast.JoinedStr):
        for field in node.values:
            if isinstance(field, ast.FormattedValue):
                yield field.value
                yield from _fstring_values(field.format_spec)


def _python_code(text: str) -> str:
    tokens = []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            continue
        if token.type in FSTRING_TEXT:
            tokens.append(" @ ")
        elif token.type == tokenize.STRING and token.string[:2].lower().startswith(("f", "rf")):
            # Python 3.10 and 3.11 tokenize each f-string as a single STRING.
            tokens.append(" @ ")
            fstring = ast.parse(token.string, mode="eval").body
            for value in _fstring_values(fstring):
                segment = ast.get_source_segment(token.string, value)
                if segment is not None:
                    # Parentheses keep multiline expressions in their original continuation context.
                    tokens.extend((_python_code(f"({segment})"), " @ "))
        elif token.type == tokenize.STRING:
            literal = ARCH_LITERAL.fullmatch(token.string)
            tokens.append(f'"{literal["arch"]}"' if literal else " @ ")
        else:
            tokens.append(token.string)
    return " ".join(tokens)


def _capability_boundaries(name: str, source: str) -> list[str]:
    if not name.startswith(COMMON_PREFIXES + IR_PREFIXES):
        return []
    violations = [
        f"{name}: Rule B: Ascend capability ID {cap} in neutral code"
        for cap in re.findall(r'"(ascend\.[a-z0-9_.]+)"', source)
    ]
    if name.startswith(COMMON_PREFIXES) or name in CAPABILITY_VERIFIER:
        violations.extend(
            f"{name}: Rule B: architecture include {m[1]}" for m in ARCH_INCLUDE.finditer(source)
        )
        identifiers = set(re.findall(r"\b\w*(?:Ascend\w*|ascend_capabilities)\b", _cpp_code(source)))
        if name in COMMON_HEADERS:
            identifiers.update(ASCEND_IDENTIFIERS.findall(_cpp_code(source)))
        violations.extend(f"{name}: Rule B: Ascend-specific identifier {i}" for i in sorted(identifiers))
    return violations


def find_violations(root: Path) -> list[str]:
    """Return diagnostics for all three rules relative to the supplied source root."""
    violations = []
    if (root / HANDLER_HEADER).exists():
        violations.append(f"{HANDLER_HEADER}: Rule A: retired handler header")
    retired_dirs = tuple(
        f"{base}/backend/{arch}/" for base in ("include/pypto", "src") for arch in ("910", "950")
    )
    for source_root in ("include", "src", "python"):
        for path in sorted((root / source_root).rglob("*")):
            if not path.is_file():
                continue
            name = path.relative_to(root).as_posix()
            retired_dir = name.startswith(retired_dirs)
            if retired_dir:
                violations.append(f"{name}: Rule B: architecture files belong under backend/ascend/")
            if path.suffix not in CPP_SUFFIXES | PYTHON_SUFFIXES:
                continue
            source = path.read_text(encoding="utf-8")
            if path.suffix in CPP_SUFFIXES:
                source = strip_cpp_comments(source)
                code = _cpp_code(source)
            else:
                code = _python_code(source)
            if RETIRED_HANDLER.search(code):
                violations.append(f"{name}: Rule A: retired handler interface")
            ascend_pto_ops = path.match("src/backend/ascend/pto_ops_*.cpp")
            if (
                retired_dir
                or (name.startswith(ARCH_PREFIXES) and not ascend_pto_ops)
                or name == "python/bindings/modules/backend.cpp"
            ):
                continue
            if path.suffix in CPP_SUFFIXES:
                violations.extend(_capability_boundaries(name, source))
            comparisons = len(FORWARD_COMPARISON.findall(code)) + len(REVERSE_COMPARISON.findall(code))
            references = len(BACKEND_TYPE.findall(code))
            if comparisons or references:
                violations.append(
                    f"{name}: Rule C: expected 0 target comparisons and 0 BackendType "
                    f"references, found {comparisons} and {references}"
                )
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    violations = find_violations(args.root)
    if violations:
        print("\n".join(violations), file=sys.stderr)
        return 1
    print("Backend boundaries check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
