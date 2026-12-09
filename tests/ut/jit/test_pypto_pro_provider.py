# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Device ABI, view offsets and directions for the optional Pro adapter."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
from pypto import DataType
from pypto.backend.pypto_pro_hbg import prepare_task
from pypto.jit.external.contracts import Access, CompileTarget, KernelRequest, ParameterSpec, TensorSpec
from pypto.jit.external.validation import ContractError


def _inputs():
    tensor = TensorSpec((1, 64), DataType.FP32, strides=(64, 1), alignment=64)
    parameters = tuple(ParameterSpec(name, tensor) for name in ("x", "out"))
    request = KernelRequest(parameters, CompileTarget("a5", "ccec", "test"))
    export = SimpleNamespace(
        abi_version=1,
        compiler_version="test",
        cores=("aiv",),
        symbol="double_device",
        source="// implementation",
        headers=(),
        parameters=tuple(
            SimpleNamespace(name=p.name, dtype="float", shape=(1, 64), access=access)
            for p, access in zip(parameters, ("read", "write"), strict=True)
        ),
    )
    return request, export


def test_first_element_and_hidden_writeback():
    request, export = _inputs()
    task = prepare_task(request, export)
    assert [e.access for e in task.prepared.contract.effects] == [Access.READ, Access.WRITE]
    assert [w.parameter for w in task.prepared.contract.writebacks] == [1]
    assert task.binary_policy == "a5-text-only"
    wrapper = next(f.content for f in task.source.files if f.path == "pro_call.hpp")
    assert b"simpler::hbg::Tensor" in wrapper
    assert b" + t0.start_offset" in wrapper
    assert b" + t1.start_offset" in wrapper


def test_provider_cannot_change_tensor_shape_or_dtype():
    request, export = _inputs()
    first, second = request.parameters
    wrong = replace(first, type=replace(first.type, dtype=DataType.INT32))
    with pytest.raises(ContractError, match="dtype"):
        prepare_task(replace(request, parameters=(wrong, second)), export)
    export.parameters[0].shape = (2, 32)
    with pytest.raises(ContractError, match="shape"):
        prepare_task(request, export)


def test_first_element_pointer_cannot_apply_the_offset_twice():
    from pypto.jit.external.contracts import ABIParameter, ABIValue  # noqa: PLC0415
    from pypto.jit.external.validation import validate_prepared  # noqa: PLC0415

    request, export = _inputs()
    prepared = prepare_task(request, export).prepared
    abi = prepared.native_abi
    twice = replace(abi, parameters=(*abi.parameters, ABIParameter(0, ABIValue.OFFSET, 8, 8)))
    with pytest.raises(ContractError, match="already includes offset"):
        validate_prepared(replace(prepared, native_abi=twice))


def test_pro_cannot_admit_a_strided_view_as_packed():
    request, export = _inputs()
    first, second = request.parameters
    strided = replace(first, type=replace(first.type, strides=(128, 2)))
    with pytest.raises(ContractError, match="packed"):
        prepare_task(replace(request, parameters=(strided, second)), export)


@pytest.mark.parametrize("first", ["pypto", "pypto_pro"])
def test_optional_compilers_share_one_process(first):
    import importlib.util  # noqa: PLC0415
    import subprocess  # noqa: PLC0415
    import sys  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    package = importlib.util.find_spec("pypto_pro")
    if not package or not any(
        (Path(root) / "interop.py").exists() for root in package.submodule_search_locations or ()
    ):
        pytest.skip("optional PyPTO Pro device export is unavailable")
    second = "pypto_pro" if first == "pypto" else "pypto"
    source = (
        f"import {first}\nimport {second}\n"
        "from pypto import pypto_core\n"
        "from pypto_pro import interop\n"
        "assert pypto.ir.Function is pypto_core.ir.Function\n"
        "assert pypto.ir.Function is not pypto_pro.ir.Function\n"
        "assert interop.inspect_kernel(object()) is None\n"
    )
    subprocess.run([sys.executable, "-c", source], check=True)
