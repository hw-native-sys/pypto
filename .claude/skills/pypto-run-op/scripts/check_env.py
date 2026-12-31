# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Check a PyPTO source build in the current shell without installing or fetching dependencies."""

# Resolve PyPTO and Simpler imports only after selecting the requested runtime layout.
# ruff: noqa: PLC0415

import argparse
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from importlib import import_module
from pathlib import Path
from unittest.mock import patch

from runtime_layout import check_layout, selected_root


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check_origin(name: str, directory: Path) -> None:
    path = Path(import_module(name).__file__).resolve()
    print(f"{name} = {path}")
    require(path.is_relative_to(directory), f"{name} loaded from {path}, expected it under {directory}")


def check_ptoas(root: Path) -> None:
    from pypto.backend._ptoas_locate import check_ptoas_version, find_ptoas_binary

    versions = (root / "toolchain/versions.env").read_text()
    pin = re.search(r"^PTOAS_VERSION=v?([\d.]+)\s*$", versions, re.MULTILINE)
    if pin is None:
        raise RuntimeError("Cannot read PTOAS_VERSION from toolchain/versions.env")
    binary = find_ptoas_binary()
    print(f"PTOAS pin = {pin[1]}, selected launcher = {binary}")
    if not binary:
        raise RuntimeError("No executable PTOAS launcher. Check PTOAS_ROOT and PATH")
    output = check_ptoas_version(binary)
    print(output)
    match = re.search(r"\bptoas(?:\s+version)?\s+v?([\d.]+)(?=\s|$)", output)
    require(bool(match and match[1] == pin[1]), f"Expected pinned PTOAS {pin[1]}, got {output!r}")


def check_isa(root: Path) -> str:
    from simpler_setup.pto_isa import get_pto_isa_clone_path, prepared_pto_isa_root, read_pto_isa_pin

    expected = read_pto_isa_pin(root / "runtime/pto_isa.pin")
    actual = read_pto_isa_pin()
    print(f"PTO ISA location = {get_pto_isa_clone_path()}, expected = {expected}")
    require(actual == expected, f"Selected simpler pins {actual}, expected {expected}")
    isa = prepared_pto_isa_root()
    print(f"Clean pinned PTO ISA = {isa}")
    return isa


def check_runtime(root: Path, target: str, runtime: str | None = None) -> None:
    from pypto.pypto_core.passes import RuntimeKind, runtime_kind_to_name
    from pypto.runtime.runtime_pin import check_runtime_pin

    status = check_runtime_pin(checkout_root=root)
    print(f"simpler gitlink = {status.pinned}, checkout = {status.expected}, binding = {status.installed}")
    print(f"binding path = {status.extension_path}")
    require(status.matches and status.pinned == status.expected, "Verify runtime gitlink and rebuild simpler")
    import_module("pypto.runtime.task_interface")  # Load Worker and its dependencies too.

    from simpler_setup import RuntimeBuilder

    isa = check_isa(root)
    name = runtime or runtime_kind_to_name(RuntimeKind.TENSORMAP_AND_RINGBUFFER)
    print(f"Checking {target}/{name}")
    # Onboard RuntimeCompiler constructors normally call the fetching resolver.
    # Restrict this process to the already validated checkout, including on a race.
    with patch("simpler_setup.pto_isa.ensure_pto_isa_root", return_value=isa):
        binaries = RuntimeBuilder(platform=target).get_binaries(name, build=False)
    print(f"Verified prebuilt runtime = {binaries}")


def preprocessing_flags(args: list[str], directory: Path, db: Path) -> list[str]:
    """Preserve include order while extracting flags for the CCU probe."""
    args_iter = iter(args)
    flags = []
    for arg in args_iter:
        if arg.startswith("-include"):
            header = arg.removeprefix("-include") or next(args_iter, None)
            if not header or header.startswith(("-", "@")):
                raise ValueError(f"Missing or unsupported -include header in {db}: {header!r}")
            # Keep the compiler's working-directory and include-path search order.
            flags.extend(("-include", header))
            continue
        if arg in ("-D", "-U", "-isystem", "-iquote", "-I"):
            value = next(args_iter, None)
            if not value:
                raise ValueError(f"Missing {arg} value in {db}")
            arg += value
        if arg.startswith(("-D", "-U", "-std=")):
            flags.append(arg)
        else:
            for option in ("-isystem", "-iquote", "-I"):
                if arg.startswith(option):
                    path = arg[len(option) :]
                    flags.extend((option, str((directory / path).resolve())))
                    break
    return flags


def ccu_flags(root: Path, source: Path, database: Path | None) -> tuple[list[str], Path | None]:
    """Extract preprocessing flags and their working directory without running the database command."""
    candidates = [database] if database else sorted((root / "runtime/build").rglob("compile_commands.json"))
    matches = []
    for db in candidates:
        cache = db.with_name("CMakeCache.txt")
        if cache.is_file():
            sdk = re.search(r"^ASCEND_HOME_PATH:[^=]+=(.+)$", cache.read_text(), re.MULTILINE)
            if sdk and Path(sdk[1]).resolve() != Path(os.environ["ASCEND_HOME_PATH"]).resolve():
                if database:
                    raise ValueError(f"{db} was configured for another SDK at {sdk[1]}")
                continue
        for entry in json.loads(db.read_text()):
            directory = Path(entry["directory"])
            if (directory / entry["file"]).resolve() != source:
                continue
            args = entry.get("arguments") or shlex.split(entry["command"])
            flags = preprocessing_flags(args, directory, db)
            if flags:
                matches.append((db, flags, directory))
    if not matches:
        if database:
            raise ValueError(f"No compile flags for {source} in {database}")
        return [], None
    db, flags, directory = matches[0]
    if any((other_flags, cwd) != (flags, directory) for _, other_flags, cwd in matches[1:]):
        raise ValueError("Multiple CCU configurations found. Select the host --compile-commands file.")
    print(f"CCU preprocessing flags from {db}, working directory = {directory}")
    return flags, directory


def check_ccu(
    root: Path, compiler: str, flags: list[str], source: Path | None, database: Path | None
) -> None:
    """Use the selected build's flags first, with a cold-build fallback."""
    base = root / "runtime/src"
    if source is None:
        candidates = list(base.rglob("ccu_domain_registration_hcomm.cpp"))
        if len(candidates) != 1:
            raise ValueError("Cannot identify the A5 CCU translation unit. Specify --ccu-source.")
        source = candidates[0]
    source = source.resolve(strict=True)
    if not source.is_relative_to(root / "runtime"):
        raise ValueError("Select CCU source from the current runtime checkout")
    require(bool(os.environ.get("ASCEND_HOME_PATH")), "Source the CANN environment before the A5 check")
    sdk = Path(os.environ["ASCEND_HOME_PATH"])
    build_flags, directory = ccu_flags(root, source, database)
    if not build_flags:
        print("No matching compile database. Using layout hints and CXXFLAGS for this first build.")
        includes = [base / "common", base / "common/platform/include"]
        includes.extend(parent / "include" for parent in source.parents if parent.is_relative_to(base))
        for prefix in (sdk, sdk / f"{platform.machine()}-linux"):
            includes.extend(
                prefix / rel
                for rel in (
                    "include",
                    "pkg_inc",
                    "pkg_inc/runtime",
                    "include/hccl",
                    "include/hcomm/ccu",
                    "pkg_inc/hcomm/ccu",
                )
            )
        build_flags = [f"-I{p}" for p in includes if p.is_dir()]
    cmd = [compiler, "-std=c++17", *flags, *build_flags, "-fsyntax-only", str(source)]
    print(f"A5 CCU header probe = {shlex.join(cmd)}")
    result = subprocess.run(cmd, cwd=directory, capture_output=True, text=True, timeout=90, check=False)
    if result.returncode:
        raise RuntimeError(
            f"A5 CCU compilation failed against {sdk}. Check HCOMM headers, namespace, enums and flags.\n"
            + "\n".join(result.stderr.splitlines()[:18])
        )


def check_compilers(
    root: Path, target: str, before_build: bool, ccu_source: Path | None, database: Path | None
) -> None:
    from simpler_setup import KernelCompiler, parse_platform

    arch, variant = parse_platform(target)
    compiler = KernelCompiler(platform=target)
    if variant == "sim":
        tools = compiler.gxx15
        args = tools.get_cmake_args()
        paths = [
            tools.cxx_path,
            *(
                arg.split("=", 1)[1]
                for arg in args
                if arg.startswith(("-DCMAKE_C_COMPILER=", "-DCMAKE_CXX_COMPILER="))
            ),
        ]
        suffix = re.search(r"g\+\+-(\d+)$", tools.cxx_path)
        for name in dict.fromkeys(paths):
            version = subprocess.check_output([name, "-dumpversion"], text=True, timeout=10).strip()
            print(f"{name} = {version}")
            if suffix:
                require(
                    int(version.split(".")[0]) >= int(suffix[1]), f"{name} {version} needs GCC {suffix[1]}+"
                )
    else:
        for path in (
            compiler.ccec.cxx_path,
            compiler.ccec.linker_path,
            compiler.aarch64.cc_path,
            compiler.aarch64.cxx_path,
        ):
            require(os.access(path, os.X_OK), f"Missing executable {path}")
        require(bool(shutil.which("npu-smi")), "npu-smi missing from PATH")
        if before_build and arch == "a5":
            command = shlex.split(os.environ.get("CXX") or compiler.host_gxx.cxx_path)
            check_ccu(
                root, command[0], command[1:] + shlex.split(os.getenv("CXXFLAGS", "")), ccu_source, database
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pypto", type=Path, required=True, help="PyPTO source root")
    parser.add_argument("--lib", type=Path, help="Also check this pypto-lib checkout and golden.run")
    parser.add_argument("--platform", required=True, help="Platform supported by PyPTO and simpler")
    parser.add_argument(
        "--runtime-root",
        type=Path,
        help="Require effective imports from this package directory (default RUNTIME_ROOT)",
    )
    parser.add_argument(
        "--ccu-source", type=Path, help="CCU registration translation unit for --before-build"
    )
    parser.add_argument(
        "--compile-commands", type=Path, help="Current host compile_commands.json for the CCU probe"
    )
    parser.add_argument("--runtime", help="Runtime implementation selected by the case (default PyPTO TMR)")
    parser.add_argument(
        "--before-build", action="store_true", help="Check runtime sources before installation"
    )
    args = parser.parse_args()
    root = args.pypto.resolve()
    print(
        f"{platform.machine()} Python {platform.python_version()} at {sys.executable}, target {args.platform}"
    )
    for repo in [root] + ([args.lib.resolve()] if args.lib else []):
        revision = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True)
        print(f"{repo} = {revision.strip()}")
    if args.before_build:
        sys.path.insert(0, str(root / "runtime"))
        check_origin("simpler_setup", root / "runtime/simpler_setup")
    else:
        print(f"Runtime identity = {check_layout(root, selected_root(args.runtime_root))}")
    check_origin("pypto", root / "python/pypto")
    check_origin("pypto.pypto_core", root / "python/pypto")
    print(f"torch = {import_module('torch').__version__}")
    if args.lib:
        check_origin("golden", args.lib.resolve() / "golden")
        require(callable(getattr(import_module("golden"), "run", None)), "Expected golden.run")
    check_ptoas(root)
    from pypto._target import _parse_platform

    _parse_platform(args.platform)
    check_compilers(root, args.platform, args.before_build, args.ccu_source, args.compile_commands)
    if args.before_build:
        from simpler_setup.platform_info import discover_runtimes, parse_platform

        expected = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD:runtime"], text=True)
        actual = subprocess.check_output(["git", "-C", str(root / "runtime"), "rev-parse", "HEAD"], text=True)
        require(expected == actual, f"Expected simpler {expected.strip()}, got {actual.strip()}")
        if args.runtime:
            available = discover_runtimes(parse_platform(args.platform)[0])
            require(args.runtime in available, f"Unknown runtime {args.runtime}. Available {available}")
        check_isa(root)
        print("Source prerequisites OK. Installed binaries have not been checked.")
        return
    check_runtime(root, args.platform, args.runtime)
    print("Preflight OK. Device allocation, kernel execution and numerical accuracy remain unchecked.")


if __name__ == "__main__":
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f"Preflight failed ({type(exc).__name__}) {exc}")
