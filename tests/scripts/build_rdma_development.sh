#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
set -euo pipefail
cd "$(dirname "$0")/../.."
source <(tr -d '\r' < .claude/skills/testing/load-env.sh)
cmake -B build -DCMAKE_BUILD_TYPE=RelWithDebInfo -DPYPTO_DEBUG_INFO_LEVEL=1 \
    -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
    -Dnanobind_DIR="$(.venv/bin/python -m nanobind --cmake_dir)"
cmake --build build --parallel "$PYPTO_BUILD_JOBS"
# Loading generated signatures uses the real SDK enums. Build its Host binding
# locally, without the ALL target that builds device runtimes or uses devices.
cmake -S runtime -B runtime/build -DCMAKE_BUILD_TYPE=Release \
    -DPython_EXECUTABLE="$PWD/.venv/bin/python" \
    -Dnanobind_DIR="$(.venv/bin/python -m nanobind --cmake_dir)"
cmake --build runtime/build --target _task_interface --parallel "$PYPTO_BUILD_JOBS"
