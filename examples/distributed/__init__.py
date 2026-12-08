# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Distributed examples for simulator and Gloo/SHMEM execution.

The 16-step simulator series starts at 01_hello_rank.py and ends at
16_putting_it_together.py. It covers programming and synchronization primitives
before composing them into collectives.

gloo_shmem_collectives.py exercises collectives with TorchNPU SHMEM windows.
gloo_shmem_utils.py provides shared preparation and execution helpers.
"""
