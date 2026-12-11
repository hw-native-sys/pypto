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
: "${ASCEND_HOME_PATH:?source the CANN environment first}"
pto_root="${1:?pass the runtime-pinned PTO-ISA source directory}"
source_file="${2:-tests/ut/codegen/fixtures/rdma_native_adapter.cpp}"
runtime_root="$PWD/runtime"
mkdir -p build/rdma-native
"$ASCEND_HOME_PATH/bin/ccec" -c -O2 -g -x cce -std=c++17 --cce-aicore-only \
    --cce-aicore-arch=dav-c220-vec -DMEMORY_BASE \
    -DPTO_RDMA_SUPPORTED -DPTO_RDMA_BACKEND_IN_DIE_SUPPORTED \
    -I"$pto_root/include" -I"$pto_root/pkg_inc" -I"$pto_root/kernels/include" \
    -I"$runtime_root/src/a2a3/runtime/tensormap_and_ringbuffer/runtime" \
    -I"$runtime_root/src/common" -I"$runtime_root/src/common/task_interface" \
    -I"$runtime_root/src/common/platform/include" -I"$runtime_root/src/common/worker" \
    -I"$runtime_root/src/a2a3/platform/include" \
    -I"$runtime_root/src/a2a3/runtime/tensormap_and_ringbuffer/runtime" \
    -I"$runtime_root/src/a2a3/runtime/tensormap_and_ringbuffer/common" \
    "$source_file" -o build/rdma-native/adapter.o
