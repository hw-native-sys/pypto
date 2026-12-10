#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# Run both phases from the same checkout and toolchain environment. Only the
# device grant comes from the task queue. The generated activate.sh sets up
# CANN, the toolchain bundle, PTOAS bindings and the job's Python environment.
set -eu
exec env -i HOME="$HOME" USER="$(id -un)" PATH=/usr/bin:/bin LANG=C.UTF-8 \
    PTOAS_ROOT="$PWD/ptoas-bin" TASK_DEVICE="${TASK_DEVICE:-}" \
    bash -ec '
        source ./activate.sh
        export LD_LIBRARY_PATH="$3${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        exec bash tests/st/runtime/kernel/run_gloo_shmem_st.sh "$1" "$2"
    ' bash "$@"
