# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A runtime scope closes local tensor handles, including aliases of local buffers."""

import pypto.language as pl
import pytest
from pypto import passes


def verify(source):
    program = passes.convert_to_ssa()(pl.parse_program(source))
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.RuntimeScopeLifetimeValid)
    return passes.PropertyVerifierRegistry.verify(properties, program)


@pytest.mark.parametrize("scope", ["scope", "manual_scope"])
@pytest.mark.parametrize("allocate", [False, True])
def test_read_alias_after_scope(scope, allocate):
    source = f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[64], pl.FP32]):
        with pl.{scope}():
            buffer = {"pl.create_tensor([64], dtype=pl.FP32)" if allocate else "x"}
            alias = buffer
        with pl.scope():
            element = pl.tensor.read(alias, [0])
"""
    diagnostics = verify(source)
    if allocate and scope == "scope":
        (error,) = diagnostics
        assert "alias" in error.message and "after its AUTO runtime scope has closed" in error.message
    else:
        assert diagnostics == []


@pytest.mark.parametrize("dispatch", ["result = self.fill(buf)", "result, tid = pl.submit(self.fill, buf)"])
@pytest.mark.parametrize("source", ["x", "pl.create_tensor([64], dtype=pl.FP32)"])
def test_kernel_output_inherits_buffer_lifetime(dispatch, source):
    # Normalized kernel returns identify the caller buffer by parameter slot.
    # The Submit tuple's adjacent TaskId must not affect that correspondence.
    diagnostics = verify(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def fill(self, out: pl.Out[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
        pl.store(pl.tile.full([64], pl.FP32, 1.0), [0], out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[64], pl.FP32]):
        with pl.scope():
            buf = {source}
            {dispatch}
        element = pl.tensor.read(result, [0])
""")
    if source == "x":
        assert diagnostics == []
    else:
        (error,) = diagnostics
        assert "result" in error.message and "after its AUTO runtime scope has closed" in error.message


def test_tuple_of_outer_tensors_keeps_parameter_lifetime():
    diagnostics = verify("""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[64], pl.FP32]):
        with pl.manual_scope():
            pair = (x, x)
            y = pair[0]
        element = pl.tensor.read(y, [0])
""")
    assert diagnostics == []


@pytest.mark.parametrize("pair", ["(local, x)", "self.outputs(local, x)", "(x, (local, x))[1]"])
@pytest.mark.parametrize("slot", [0, 1])
def test_tuple_alias_preserves_each_fields_lifetime(pair, slot):
    diagnostics = verify(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def outputs(self, a: pl.Tensor[[64], pl.FP32], b: pl.Tensor[[64], pl.FP32]
    ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
        return a, b

    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[64], pl.FP32]):
        with pl.scope():
            local = pl.create_tensor([64], dtype=pl.FP32)
            pair = {pair}
            alias = pair
        t = alias[{slot}]
        element = pl.tensor.read(t, [0])
""")
    if slot == 0:
        (error,) = diagnostics
        assert "variable 't" in error.message and "after its AUTO runtime scope has closed" in error.message
    else:
        assert diagnostics == []


@pytest.mark.parametrize("return_stmt", ["", "return pair"], ids=["omitted", "forwarded"])
def test_pre_normalization_wrapper_tuple_with_unknown_lineage(return_stmt):
    # Before return normalization, the wrapper exposes zero or one return
    # expressions for two tensor fields backed by caller-owned buffers.
    diagnostics = verify(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def outputs(self, a: pl.Tensor[[64], pl.FP32], b: pl.Tensor[[64], pl.FP32]
    ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
        return a, b

    @pl.function(type=pl.FunctionType.Group)
    def wrapper(self, a: pl.Tensor[[64], pl.FP32], b: pl.Tensor[[64], pl.FP32]
    ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
        pair = self.outputs(a, b)
        {return_stmt}

    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, a: pl.Tensor[[64], pl.FP32], b: pl.Tensor[[64], pl.FP32]):
        with pl.scope():
            pair = self.wrapper(a, b)
            first = pair[0]
            second = pair[1]
        first_value = pl.tensor.read(first, [0])
        second_value = pl.tensor.read(second, [0])
""")
    assert diagnostics == []


def test_invalid_extern_return_contract_leaves_lifetime_unknown(tmp_path):
    # Malformed extern return metadata must not abort default verification;
    # the call leaves ownership unknown rather than raising an exception.
    stub = tmp_path / "stub.cpp"
    stub.write_text("// stub\n")
    diagnostics = verify(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV, external_source={str(stub)!r})
    def output(self, x: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]: ...

    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[64], pl.FP32]):
        with pl.scope():
            result = self.output(x)
        element = pl.tensor.read(result, [0])
""")
    assert diagnostics == []


def test_nested_manual_allocation_is_hoisted_only_one_scope():
    diagnostics = verify("""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[64], pl.FP32]):
        with pl.scope():
            with pl.manual_scope():
                buf = pl.create_tensor([64], dtype=pl.FP32)
                first = pl.tensor.read(buf, [0])
            second = pl.tensor.read(buf, [1])
        invalid = pl.tensor.read(buf, [2])
""")
    (error,) = diagnostics
    assert "buf" in error.message and "after its AUTO runtime scope has closed" in error.message


def test_control_flow_result_survives_runtime_scope():
    assert (
        verify("""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[64], pl.FP32], flag: pl.Scalar[pl.INDEX]):
        if flag > 0:
            with pl.scope():
                alias = x
        else:
            alias = x
        value = pl.tensor.read(alias, [0])
""")
        == []
    )


def test_carry_cannot_outlive_its_local_initializer():
    diagnostics = verify("""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, x: pl.Tensor[[64], pl.FP32], n: pl.Scalar[pl.INDEX]):
        with pl.scope():
            scratch = pl.create_tensor([64], dtype=pl.FP32)
            for i, (carry,) in pl.range(n, init_values=(scratch,)):
                result = pl.yield_(carry)
        value = pl.tensor.read(result, [0])
""")
    (error,) = diagnostics
    assert "result" in error.message and "after its AUTO runtime scope has closed" in error.message


@pytest.mark.parametrize("scope", ["scope", "manual_scope"])
@pytest.mark.parametrize("allocate_inside", [False, True])
def test_reassigned_tensor_write_preserves_target_lifetime(scope, allocate_inside):
    outer_setup = "" if allocate_inside else "            scratch = pl.create_tensor([2], dtype=pl.INT32)\n"
    inner_setup = (
        "                scratch = pl.create_tensor([2], dtype=pl.INT32)\n" if allocate_inside else ""
    )
    diagnostics = verify(f"""@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration, auto_scope=False)
    def main(self, flag: pl.Scalar[pl.INT32]):
        with pl.scope():
{outer_setup}            with pl.{scope}():
{inner_setup}                scratch = pl.write(scratch, [0], flag)
            _ = pl.read(scratch, [0])
""")
    if allocate_inside and scope == "scope":
        (error,) = diagnostics
        assert "scratch" in error.message and "after its AUTO runtime scope has closed" in error.message
    else:
        assert diagnostics == []


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
