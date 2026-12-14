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

phase="${1:?expected prepare or run}"
artifacts="${2:?expected an artifact directory}"
suite=tests/st/runtime/kernel
# Keep the CPU prepare phase device-free; the device phase imports torch_npu explicitly.
export TORCH_DEVICE_BACKEND_AUTOLOAD=0
case "$phase" in
    prepare) ;;
    run)
        if [[ ! ${TASK_DEVICE:-} =~ ^([0-9]+),([0-9]+)$ ]] || [[ ${BASH_REMATCH[1]} == "${BASH_REMATCH[2]}" ]]; then
            echo "SHMEM ST requires two distinct allocated devices, got '${TASK_DEVICE:-}'" >&2
            exit 1
        fi
        export ASCEND_RT_VISIBLE_DEVICES="$TASK_DEVICE"
        export GLOO_SOCKET_IFNAME=lo
        reports="$artifacts/reports"
        mkdir -p "$reports"
        ;;
    *) echo "expected prepare or run, got '$phase'" >&2; exit 2 ;;
esac

for runtime in tensormap_and_ringbuffer host_build_graph; do
    export PYPTO_SHMEM_RUNTIME="$runtime"
    export PYPTO_SHMEM_EAGER_ARTIFACTS="$artifacts/$runtime"
    if [[ $phase == prepare ]]; then
        python examples/distributed/gloo_shmem_collectives.py --prepare-only \
            --runtime "$runtime" --artifacts "$PYPTO_SHMEM_EAGER_ARTIFACTS"
        python "$suite/capture_kernels.py" --runtime "$runtime" --artifacts "$PYPTO_SHMEM_EAGER_ARTIFACTS"
    else
        for mode in eager capture; do
            # The capture test checks the Torch tensor-retirement path in both task-queue
            # modes; the eager test does not read TASK_QUEUE_ENABLE.
            if [[ $mode == capture ]]; then
                queues="0 1"
            else
                queues=1
            fi
            for queue in $queues; do
                echo "Running two-rank SHMEM ST ($runtime, $mode, TASK_QUEUE_ENABLE=$queue)"
                report_prefix="$reports/$runtime-$mode-q$queue-rank"
                TASK_QUEUE_ENABLE="$queue" python -m torch.distributed.run --nnodes=1 --nproc-per-node=2 \
                    --rdzv-backend=c10d --rdzv-endpoint=127.0.0.1:0 --local-addr=127.0.0.1 \
                    -m pytest "$suite/test_gloo_shmem_${mode}.py" --platform=a2a3 -n 0 -v -s \
                    --junitxml="$report_prefix-\${local_rank}.xml"
                # torchrun expands ${local_rank} for each worker. Pytest alone exits zero on skips.
                for rank in 0 1; do
                    report="$report_prefix-$rank.xml"
                    if ! grep -q "<testcase " "$report" 2>/dev/null ||
                        ! grep -q 'tests="[1-9]' "$report" 2>/dev/null ||
                        grep -q 'skipped="[1-9]' "$report" 2>/dev/null ||
                        grep -q "<skipped" "$report" 2>/dev/null; then
                        echo "Missing SHMEM test pass for $runtime/$mode (queue $queue) on rank $rank ($report)" >&2
                        grep -o '<testsuite [^>]*' "$report" 2>/dev/null | head -n 1 >&2 || true
                        exit 1
                    fi
                done
            done
        done
    fi
done
