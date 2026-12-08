# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Return contracts and tensor bindings across JIT specialization and parsing."""

import ast

import pypto.language as pl
import pytest
from pypto import DataType, ir
from pypto.jit._specialize_body import BodyTransformer
from pypto.jit.specializer import TensorMeta


def test_loop_store_and_opaque_tuple_result_resolve_factory_annotations():
    rows = 2
    payload_dtype = pl.FP32

    @pl.jit.incore
    def stage(
        src: pl.Tensor[[rows, 8], payload_dtype], dst: pl.Tensor[[4, 8], payload_dtype]
    ) -> tuple[pl.Tensor[[4, 8], payload_dtype], pl.Tensor[[rows, 8], payload_dtype]]:
        for row in pl.range(2):
            tile = pl.load(src, [row, 0], [1, 8])
            dst = pl.store(tile, [row, 0], dst)
        # This local has no TensorMeta, so the second slot requires the eager annotation.
        other = pl.tensor.add(src, src)
        return dst, other

    func = stage.specialize().get_function("stage")
    assert func is not None
    first, second = func.return_types
    ir.assert_structural_equal(first, func.params[1].type)
    ir.assert_structural_equal(second, func.params[0].type)


@pytest.mark.parametrize(
    "writeback",
    [
        "pl.store(tile, [i], dst)",
        "pl.tile.store(tile, [i], output_tensor=dst)",
        "pl.assemble(dst, src, [i])",
        "pl.tensor.assemble(source=src, offset=[i], target=dst)",
    ],
)
@pytest.mark.parametrize("other_target", ["dst", "src"])
def test_only_self_writebacks_preserve_loop_metadata(writeback, other_target):
    meta = TensorMeta((4,), DataType.FP32)
    transform = BodyTransformer({"dst": meta}, set())
    transform.visit(
        ast.parse(f"""
for i in pl.range(4):
    with pl.simt_scope():
        dst = private
    while flag:
        if predicate:
            dst = {writeback}
        else:
            {other_target} = opaque()
""")
    )
    assert transform.tensor_meta("dst") == (None if other_target == "dst" else meta)


def test_unannotated_entry_rebound_parameter_derives_return_shape():
    @pl.jit
    def entry(x: pl.Tensor[[8], pl.FP32]):
        x = pl.slice(x, [4], [0])
        return x

    func = entry.specialize().get_function("entry")
    assert func is not None
    (result,) = func.return_types
    assert isinstance(result, ir.TensorType)
    (extent,) = result.shape
    assert isinstance(extent, ir.ConstInt) and extent.value == 4
