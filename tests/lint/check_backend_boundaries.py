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
import io
import re
import sys
import tokenize
from collections import Counter
from pathlib import Path

from _cpp_text import strip_cpp_comments

BACKEND_HEADER = "include/pypto/backend/common/backend.h"
HANDLER_HEADER = "include/pypto/backend/common/backend_handler.h"
FROZEN_HANDLER_METHODS = {
    "BuildCrossCoreTransferView",
    "GetAccToNzGmStoreMaxCols",
    "GetC2VConsumerRingSlotCount",
    "GetDefaultSimPlatform",
    "GetExtraPtoasFlags",
    "GetGmAccessGranularityBytes",
    "GetHardwareLoopProfile",
    "GetL0CostModel",
    "GetL0FractalAlignment",
    "GetL0cMAlignment",
    "GetL2CacheLineBytes",
    "GetLaunchSpecCoreCountMethod",
    "GetMinL0TileDim",
    "GetPtoTargetArch",
    "GetRecommendedInnermostDimBytes",
    "GetSimtLimits",
    "GetSyncResourceCatalog",
    "GetTcvtAdjacency",
    "GetUrmaScatterScratchBytes",
    "HasHardwareLoopEvidence",
    "HonorsHighPrecisionAlgorithm",
    "RequiresGMPipeBuffer",
    "RequiresLevel3TmpScratch",
    "RequiresLowPrecisionMatScratch",
    "RequiresNoSplitDualAivDispatch",
    "RequiresRuntimeSubblockBridge",
    "RequiresSplitLoadTpopWorkaround",
    "RequiresVtoCFractalAdapt",
    "SplitsCubeToVectorTransportInHardware",
    "SupportsAccToGmDtype",
    "SupportsBf16AtomicAdd",
    "SupportsC2VFixpipeEpilogue",
    "SupportsFixpipePreQuant",
    "SupportsIncoreDataType",
    "SupportsLocalPipeDepth",
    "SupportsMatToBiasMove",
    "SupportsOrderingCompareDataType",
    "SupportsRegType",
    "SupportsRuntimeBoundLocalSoftwarePipeline",
    "SupportsVecFp8NzGmStore",
}
COMMON_PREFIXES = ("include/pypto/backend/common/", "src/backend/common/")
ARCH_PREFIXES = tuple(
    f"{root}/backend/{arch}/"
    for root in ("include/pypto", "src", "python/pypto")
    for arch in ("ascend", "910", "950")
)
FACTORY_INCLUDE_ALLOWLIST = {
    ("src/backend/common/backend.cpp", "pypto/backend/910/backend_910.h"),
    ("src/backend/common/backend.cpp", "pypto/backend/950/backend_950.h"),
}
ASCEND_IDENTIFIERS = re.compile(
    r"\b(?:AscendTargetSpec|AscendKernelAbi|Ascend910Handler|Ascend950Handler|"
    r"pto_target_arch|extra_ptoas_flags|L0CostModel|SimtLimits|TcvtAdjacency)\b"
)

# (Target getter comparisons, direct C++ BackendType references). A decrease
# must tighten this baseline so the removed uses cannot be reintroduced.
LEGACY_ARCH_BRANCH_ALLOWLIST = {
    "src/backend/common/backend.cpp": (0, 4),
    "src/backend/common/pto_ops_cast.cpp": (1, 2),
    "src/backend/common/pto_ops_crosscore.cpp": (2, 0),
    "src/backend/common/pto_ops_datamove.cpp": (6, 0),
    "src/backend/common/pto_ops_distributed.cpp": (1, 0),
    "src/backend/common/pto_ops_elementwise.cpp": (5, 0),
    "src/backend/common/pto_ops_memory.cpp": (2, 0),
    "src/backend/common/pto_ops_select.cpp": (0, 2),
    "src/backend/common/sync_resources.cpp": (0, 2),
    "src/codegen/pto/pto_buffer_codegen.cpp": (1, 0),
    "src/codegen/pto/pto_codegen.cpp": (1, 0),
    "src/codegen/pto/pto_urma_codegen.cpp": (1, 0),
    "src/codegen/pto/simt_codegen.cpp": (1, 0),
    "src/codegen/pto/vf_codegen.cpp": (1, 0),
    "src/ir/transforms/expand_mixed_kernel_pass.cpp": (1, 0),
    "src/ir/transforms/insert_mx_scale_addr_pass.cpp": (1, 0),
    "src/ir/transforms/memory_reuse/storage.cpp": (1, 0),
    "src/ir/transforms/op_conversion_registry.cpp": (1, 0),
    "src/ir/verifier/verify_reg_scope.cpp": (0, 1),
}

CPP_SUFFIXES = {".c", ".cc", ".cpp", ".cxx", ".h", ".hh", ".hpp", ".hxx", ".inc", ".inl", ".ipp", ".tcc"}
PYTHON_SUFFIXES = {".py", ".pyi"}
HANDLER_START = re.compile(r"\bclass\s+BackendHandler\s*\{")
VIRTUAL_METHOD = re.compile(r"\bvirtual\s+[^;{}]*?(?P<name>~?\b\w+)\s*\(")
ARCH_INCLUDE = re.compile(r'^\s*#\s*include\s*["<](pypto/backend/(?:ascend|910|950)/[^">\n]+)[">]', re.M)
BACKEND_TYPE = re.compile(r"\bBackendType\s*::\s*Ascend(?:910B?|950)\b")

# Keep architecture literals visible to the comparison matcher and mask other
# literals so examples, document strings and generated code are not counted.
CPP_LITERAL = re.compile(
    r'R"(?P<delimiter>[^ ()\\\s]{0,16})\(.*?\)(?P=delimiter)"|"(?:\\.|[^"\\])*"|'
    r"'(?:\\.|[^'\\\n])'",
    re.DOTALL,
)
ARCH_LITERAL = re.compile(r"""(?:[rRuU])?(?P<quote>['"]{1,3})(?P<arch>a5|a2a3)(?P=quote)""")
ARCH_CALL = r"\b(?:GetPtoTargetArch|get_pto_target_arch)\s*\(\s*\)"
COMPARISON = r"(?:==|!=|<=|>=|<|>|\bis(?:\s+not)?\b)"
RECEIVER = r"(?:\b[\w:]+(?:\s*\((?:[^();{}\n]|\([^();{}\n]*\))*\))?\s*(?:->|\.|::)\s*)*"
FORWARD_COMPARISON = re.compile(rf'{ARCH_CALL}\s*\)*\s*{COMPARISON}\s*\(*\s*"(?:a5|a2a3)"')
REVERSE_COMPARISON = re.compile(rf'"(?:a5|a2a3)"\s*\)*\s*{COMPARISON}\s*\(*\s*{RECEIVER}{ARCH_CALL}')


def _cpp_code(text: str) -> str:
    return CPP_LITERAL.sub(lambda match: match[0] if ARCH_LITERAL.fullmatch(match[0]) else " @ ", text)


def _python_code(text: str) -> str:
    tokens = []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            continue
        if token.type == tokenize.STRING:
            literal = ARCH_LITERAL.fullmatch(token.string)
            tokens.append(f'"{literal["arch"]}"' if literal else " @ ")
        else:
            tokens.append(token.string)
    return " ".join(tokens)


def _handler_methods(text: str) -> Counter[str]:
    start = HANDLER_START.search(text)
    if start is None:
        return Counter()
    depth = 1
    for brace in re.finditer(r"[{}]", text[start.end() :]):
        depth += 1 if brace[0] == "{" else -1
        if depth == 0:
            body = text[start.end() : start.end() + brace.start()]
            return Counter(
                method["name"]
                for method in VIRTUAL_METHOD.finditer(body)
                if method["name"] != "~BackendHandler"
            )
    return Counter()


def _check_handler(root: Path) -> list[str]:
    violations = []
    handler_path = root / HANDLER_HEADER
    handler_text = handler_path.read_text(encoding="utf-8") if handler_path.is_file() else ""
    methods = _handler_methods(_cpp_code(strip_cpp_comments(handler_text)))
    for name in sorted(methods.keys() - FROZEN_HANDLER_METHODS):
        violations.append(f"{HANDLER_HEADER}: Rule A: new virtual method {name}")
    for name in sorted(FROZEN_HANDLER_METHODS - methods.keys()):
        violations.append(f"{HANDLER_HEADER}: Rule A: stale frozen method {name}")
    for name, count in sorted(methods.items()):
        if count > 1:
            violations.append(
                f"{HANDLER_HEADER}: Rule A: duplicate virtual method {name} ({count} declarations)"
            )

    return violations


def find_violations(root: Path) -> list[str]:
    """Return diagnostics for all three rules relative to the supplied source root."""
    violations = _check_handler(root)
    branch_counts = {}
    for source_root in ("include", "src", "python"):
        for path in sorted((root / source_root).rglob("*")):
            if path.suffix not in CPP_SUFFIXES | PYTHON_SUFFIXES or not path.is_file():
                continue
            name = path.relative_to(root).as_posix()
            if name.startswith(ARCH_PREFIXES) or name == "python/bindings/modules/backend.cpp":
                continue
            source = path.read_text(encoding="utf-8")
            if path.suffix in CPP_SUFFIXES:
                source = strip_cpp_comments(source)
                if name.startswith(COMMON_PREFIXES):
                    for match in ARCH_INCLUDE.finditer(source):
                        if (name, match[1]) not in FACTORY_INCLUDE_ALLOWLIST:
                            violations.append(f"{name}: Rule B: architecture include {match[1]}")
                code = _cpp_code(source)
            else:
                code = _python_code(source)
            if name == BACKEND_HEADER:
                for identifier in sorted(set(ASCEND_IDENTIFIERS.findall(code))):
                    violations.append(f"{name}: Rule B: Ascend-specific identifier {identifier}")
            comparisons = len(FORWARD_COMPARISON.findall(code)) + len(REVERSE_COMPARISON.findall(code))
            references = len(BACKEND_TYPE.findall(code))
            if comparisons or references:
                branch_counts[name] = (comparisons, references)

    for name in sorted(branch_counts.keys() | LEGACY_ARCH_BRANCH_ALLOWLIST.keys()):
        current = branch_counts.get(name, (0, 0))
        expected = LEGACY_ARCH_BRANCH_ALLOWLIST.get(name, (0, 0))
        if current != expected:
            violations.append(
                f"{name}: Rule C: expected {expected[0]} target comparisons and {expected[1]} BackendType "
                f"references, found {current[0]} and {current[1]}"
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
