# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared fixtures for transforms tests."""

import pytest
from pypto import backend as _backend
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary


@pytest.fixture(autouse=True)
def ascend950_backend():
    """Configure Ascend950 backend for every test, then reset.

    Replaces the per-file ``_setup_backend`` autouse fixture that is
    duplicated across expand_mixed_kernel test files.
    """
    _backend.reset_for_testing()
    _backend.set_backend_type(BackendType.Ascend950)
    try:
        yield
    finally:
        _backend.reset_for_testing()


@pytest.fixture(
    params=[False, pytest.param(True, marks=pytest.mark.ptoas_compile)],
    ids=["ir", "native"],
)
def native_ptoas(request: pytest.FixtureRequest) -> bool:
    """Collect IR checks separately from optional native assembly checks.

    Only the native variant needs an assembler and only that variant is
    selected by the required-PTOAS CI job. Never skip the IR assertions just
    because PTOAS is absent.
    """
    if request.param and find_ptoas_binary() is None:
        pytest.skip("PTOAS is not available")
    return bool(request.param)
