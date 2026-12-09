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

phase=${1:?expected prepare, ops or vf}
output=${2:?expected the per-run artifact directory}
export OMP_NUM_THREADS=1

# Both phases collect exactly the same pytest nodes, including the direct JIT
# HF32 test that patches the compiler inside its body and must run inline.
cases=(
  tests/st/runtime/cross_core/test_cross_core.py
  tests/st/runtime/cross_core/test_w2_fp4_nz_mx_scale.py
  tests/st/runtime/ops/test_matmul.py::test_fp32_matmul_clears_inherited_hf32
  tests/st/runtime/ops/test_rsqrt.py::test_a5_rsqrt_precision_ulp
  tests/st/runtime/ops/test_gemv_a5.py
  tests/st/runtime/ops/test_matmul_fp8_mixed.py
  tests/st/runtime/ops/test_matmul_mx.py
  tests/st/runtime/ops/test_fp4.py::test_direct_fp4_to_fp8_all_patterns
  tests/st/runtime/ops/test_quant_mx.py
  tests/st/runtime/ops/test_quantized_matmul_mx.py
)
args=(--platform=a5 --strict-case-discovery --prepared-cases="$output/cases")

if [[ $phase == prepare ]]; then
  exec python -m pytest "${cases[@]}" "${args[@]}" --collect-only -q --precompile-workers="${PYPTO_TEST_JOBS:?expected a compile worker limit}"
fi

if ! [[ ${TASK_DEVICE:-} =~ ^([0-9]+,){3}[0-9]+$ ]]; then
  echo "Expected four A5 card IDs from task-submit, got '${TASK_DEVICE:-}'" >&2
  exit 1
fi
IFS=, read -ra cards <<< "$TASK_DEVICE"
if [[ $(printf '%s\n' "${cards[@]}" | sort -nu | wc -l) -ne 4 ]]; then
  echo "Duplicate card IDs in TASK_DEVICE=$TASK_DEVICE" >&2
  exit 1
fi
echo "Running $phase on A5 devices $TASK_DEVICE"

case "$phase" in
  ops)
    exec python -m pytest "${cases[@]}" "${args[@]}" -v --forked -n 4 --max-worker-restart=0 \
      --device="$TASK_DEVICE" --device-group-size=1 --durations=10
    ;;
  vf)
    # Give each persistent Worker its physical card and private diagnostics.
    # The register test can land on any worker and consumes its prebuilt manifest.
    export PYPTO_RUN_VPTO_ONBOARD=1 PYPTO_SKIP_RUNTIME_PIN_CHECK=0 PYPTO_VPTO_TIMEOUT=900
    export PYPTO_REG_EXTENDED_ARTIFACTS="$output/reg" TORCH_DEVICE_BACKEND_AUTOLOAD=0
    workers=()
    for card in "${cards[@]}"; do
      workers+=(--tx "popen//env:PYPTO_VPTO_DEVICE_ID=$card//env:PYPTO_VPTO_RUNTIME_OUTPUT=$output/vf/card-$card")
    done
    status=0
    python -m pytest tests/st/runtime/vpto -k 'persistent or test_reg_extended_onboard' -v --platform=a5 \
      --dist=load "${workers[@]}" --device="$TASK_DEVICE" --device-group-size=1 --max-worker-restart=0 \
      --junitxml="$output/vf/junit.xml" || status=$?
    if [[ -f $output/vf/junit.xml ]]; then
      cp "$output/vf/junit.xml" "$output/reg/junit.xml"
    fi
    exit "$status"
    ;;
  *) echo "Unknown A5 test phase '$phase'" >&2; exit 2 ;;
esac
