# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Paths executed by the example simulator, shared with PR test selection."""

#: Topics whose examples run with default arguments.
TEACHING_DIRS = ("basics", "kernels", "orchestration")

#: Files outside the simulator ladder: a TorchNPU SHMEM example and its helpers.
_DISTRIBUTED_NON_SIMULATOR_SCRIPTS = {
    "gloo_shmem_collectives.py",
    "gloo_shmem_utils.py",
}

#: A5 examples that default to compile-only on the CPU.
A5_COMPILE_ONLY_SCRIPTS = (
    "01_register_add_mul.py",
    "02_simt_compaction.py",
    "03_simt_row_update.py",
    "04_simt_strided_copy.py",
    "05_simt_atomic_histogram.py",
    "06_simt_scalar_conversion.py",
    "10_register_softmax.py",
)


def is_simulator_example(path: str) -> bool:
    """Whether the example matrix executes this repository-relative script."""
    parts = path.split("/")
    if len(parts) != 3 or parts[0] != "examples":
        return False
    _, directory, name = parts
    if not name.endswith(".py") or name == "__init__.py":
        return False
    if directory == "distributed":
        return name not in _DISTRIBUTED_NON_SIMULATOR_SCRIPTS
    if directory == "a5":
        return name in A5_COMPILE_ONLY_SCRIPTS
    return directory in TEACHING_DIRS
