# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Run a Simpler build with POSIX file locking and a bounded nested CMake job count."""

import fcntl
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def limit_args(args: list[str], cap: int) -> list[str]:
    """Normalize job flags on either side of CMake's native-options separator."""
    kept = []
    counts = []
    i = 0
    while i < len(args):
        arg = args[i]
        i += 1
        match = re.fullmatch(r"(?:--parallel|-j|--jobs)=?([0-9]*)", arg)
        if not match:
            kept.append(arg)
            continue
        count = match[1]
        if not count and i < len(args) and args[i].isdecimal():
            count = args[i]
            i += 1
        if count:
            counts.append(int(count))
    jobs = min([cap] + [n for n in counts if n > 0])
    requested = ",".join(map(str, counts)) or "default"
    print(f"simpler {Path.cwd()} requested={requested} applied={jobs}", file=sys.stderr)
    return [*kept[:2], "--parallel", str(jobs), *kept[2:]]


def cmake(args: list[str]) -> int:
    real = os.environ["PYPTO_REAL_CMAKE"]
    if len(args) < 2 or args[0] != "--build":
        os.execv(real, [real, *args])
    # The package target itself launches child builds. Never hold their lock in its parent.
    cache = Path(args[1]) / "CMakeCache.txt"
    outer = any(a.startswith("build_package_") for a in args)
    if outer or (cache.is_file() and "CMAKE_PROJECT_NAME:STATIC=simpler\n" in cache.read_text()):
        os.execv(real, [real, *limit_args(args, 1)])
    with open(os.environ["PYPTO_CMAKE_LOCK"], "a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        return subprocess.call([real, *limit_args(args, int(os.environ["PYPTO_BUILD_JOBS"]))])


def run(command: list[str]) -> int:
    real = shutil.which("cmake")
    if not command or not real or not re.fullmatch("[1-9][0-9]*", os.getenv("PYPTO_BUILD_JOBS", "")):
        sys.exit("Need cmake, loaded PyPTO build limits and a build command")
    with tempfile.TemporaryDirectory() as directory:
        shim = Path(directory) / "cmake"
        shim.write_text(f"#!{sys.executable}\n" + Path(__file__).read_text())
        shim.chmod(0o700)
        env = dict(
            os.environ,
            PATH=directory + os.pathsep + os.environ["PATH"],
            PYPTO_REAL_CMAKE=real,
            PYPTO_CMAKE_LOCK=str(Path(directory) / "lock"),
            CMAKE_BUILD_PARALLEL_LEVEL="1",
        )
        return subprocess.call(command, env=env)


if __name__ == "__main__":
    sys.exit((cmake if Path(__file__).name == "cmake" else run)(sys.argv[1:]))
