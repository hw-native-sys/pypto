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
: "${PTOAS_ROOT:?point to the pinned PTOAS installation}"
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
pto_root="${1:?pass the runtime-pinned PTO-ISA source directory}"
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p build/rdma-native
# The native extension must have finished linking before this script starts.
.venv/bin/python -m pytest tests/ut/codegen/distributed/test_rdma_event_codegen.py \
    -n "$PYPTO_TEST_JOBS" --basetemp=build/rdma-native/pytest \
    --junitxml=build/rdma-native/rdma-codegen.xml -q
PYTHONPATH="$PWD/runtime:$PWD/runtime/python:$PYTHONPATH" \
    .venv/bin/python tests/scripts/compile_rdma_artifacts.py "$pto_root"
bash tests/scripts/compile_rdma_native_adapter.sh "$pto_root"
# This prepares real distributed artifacts; it does not run an NPU test.
.venv/bin/python -m pytest tests/st/distributed/test_l3_rdma_events.py \
    --platform=a2a3 --codegen-only -n "$PYPTO_TEST_JOBS" \
    --basetemp=build/rdma-native/artifacts \
    --junitxml=build/rdma-native/rdma-artifact-codegen.xml -q
PYTHONPATH="$PWD/runtime:$PWD/runtime/python:$PYTHONPATH" \
    .venv/bin/python tests/scripts/compile_rdma_artifacts.py "$pto_root" \
    --artifacts build/rdma-native/artifacts
