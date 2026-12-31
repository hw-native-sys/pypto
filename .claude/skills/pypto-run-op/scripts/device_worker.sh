#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Run inside the allocation. The queue stores only one line of --run text.
set -eo pipefail
: "${TASK_DEVICE:?Missing device allocation}" "${REQUEST_DIR:?}" "${PYPTO_ROOT:?}" "${SKILL_DIR:?}"
case "${RUNTIME_PLATFORM:?}" in
    a5|a2a3) ;;
    *) echo "Expected an onboard platform, got $RUNTIME_PLATFORM" >&2; exit 1 ;;
esac
if [[ ! -s "$REQUEST_DIR/request.pt" || -e "$REQUEST_DIR/outputs.pt" ]]; then
    echo "Need a fresh request with no previous outputs in $REQUEST_DIR" >&2
    exit 1
fi

source "${CANN_ENV:?}"
if [[ -n ${VENV_ACTIVATE:-} ]]; then source "$VENV_ACTIVATE"; fi
cd "${PYPTO_LIB_ROOT:?}"
export PYTHONPATH="${CHECKED_PYTHONPATH:?}"
actual=$("$CHECKED_PYTHON" "$SKILL_DIR/scripts/runtime_layout.py" --pypto "$PYPTO_ROOT")
[[ "$actual" == "${CHECKED_LAYOUT:?}" ]] || { echo "Runtime changed since preflight: $actual" >&2; exit 1; }
echo "Verified runtime $actual"
unset PYPTO_CI_DEVICE_COUNT PYPTO_BENCH
echo "Allocated devices $TASK_DEVICE"
TMPDIR=$(mktemp -d "$REQUEST_DIR/arch.XXXXXXXX")
export TMPDIR
"$PYPTO_ROOT/runtime/.claude/skills/onboard-arch-precheck/check.sh" "${RUNTIME_PLATFORM:?}"
"$CHECKED_PYTHON" .github/scripts/ci_device.py "$REQUEST_DIR" -d "$TASK_DEVICE"
test -s "$REQUEST_DIR/outputs.pt"
