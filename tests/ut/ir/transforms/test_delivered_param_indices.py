# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Read-only delivered values reuse strict lineage without rewriting call effects."""

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
import torch
from pypto import ir, passes
from pypto.debug import torch_codegen
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


@pytest.mark.parametrize(
    ("annotation", "returned", "expected"),
    [
        ("pl.Scalar[pl.INT32]", "a", [0]),
        ("pl.Tensor[[4, 16], pl.FP32]", "a", [0]),
        ("pl.Tensor[[4, 16], pl.FP32]", "b, a", [1, 0]),
    ],
)
def test_annotationless_returns_preserve_inferred_positions(annotation, returned, expected):
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: {annotation}, b: {annotation}):
        return {returned}
""")
    function = program.get_function("main")
    assert function is not None
    assert ir.returned_param_indices(function, program) == expected
    assert ir.delivered_param_indices(function, program) == expected


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("structural", [False, True])
def test_tuple_forwarding_preserves_order_duplicates_and_declared_arity(bound, structural):
    annotation = "pl.Tuple" if structural else "tuple"
    forward = (
        "result = self.inner(a, b, spare)\n        return result"
        if bound
        else "return self.inner(a, b, spare)"
    )
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def inner(self, a: pl.Out[pl.Tensor[[4, 16], pl.FP32]],
              b: pl.InOut[pl.Tensor[[4, 16], pl.FP32]],
              spare: pl.Out[pl.Tensor[[4, 16], pl.FP32]]) -> {annotation}[
                  pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32],
                  pl.Tensor[[4, 16], pl.FP32]]:
        packed = (b, a, b)
        return packed

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Out[pl.Tensor[[4, 16], pl.FP32]],
             b: pl.InOut[pl.Tensor[[4, 16], pl.FP32]],
             spare: pl.Out[pl.Tensor[[4, 16], pl.FP32]]) -> {annotation}[
                 pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32],
                 pl.Tensor[[4, 16], pl.FP32]]:
        {forward}
""")
    for name in ("inner", "main"):
        function = program.get_function(name)
        assert function is not None
        original = ir.returned_param_indices(function, program)
        assert ir.delivered_param_indices(function, program) == [1, 0, 1]
        assert len(function.return_types) == (1 if structural else 3)
        if structural:
            assert original == [None]
        # Strict query policy and caches must not leak into rewrite queries.
        assert ir.returned_param_indices(function, program) == original


@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize(
    "value", ["pl.create_tensor([4, 16], dtype=pl.FP32)", "pl.tensor.set_validshape(out, 2, 16)"]
)
def test_unknown_fresh_and_changed_view_values_keep_their_slots(bound, value):
    returned = f"result = {value}\n        return result" if bound else f"return {value}"
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, out: pl.InOut[pl.Tensor[[4, 16], pl.FP32]]) -> pl.Tensor[[4, 16], pl.FP32]:
        {returned}
""")
    function = program.get_function("main")
    assert function is not None
    assert ir.delivered_param_indices(function, program) == [None]


@pytest.mark.parametrize("bound", [False, True])
def test_nested_direct_calls_share_assigned_provenance(bound):
    returned = (
        "tmp = self.relay(out)\n        return self.relay(tmp)"
        if bound
        else "return self.relay(self.relay(out))"
    )
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def relay(self, out: pl.InOut[pl.Tensor[[4, 16], pl.FP32]]) -> pl.Tensor[[4, 16], pl.FP32]:
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, out: pl.InOut[pl.Tensor[[4, 16], pl.FP32]]) -> pl.Tensor[[4, 16], pl.FP32]:
        {returned}
""")
    function = program.get_function("main")
    assert function is not None
    assert ir.delivered_param_indices(function, program) == [0]


@pytest.mark.parametrize("supplied", [False, True])
def test_submit_keeps_task_id_and_maps_only_supplied_parameters(supplied):
    args = "source, out" if supplied else "source"
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, source: pl.Tensor[[4, 16], pl.FP32],
               out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]) -> tuple[
                   pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32]]:
        return out, source

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, source: pl.Tensor[[4, 16], pl.FP32],
             out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]) -> pl.Tuple[
                 pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32], pl.Scalar[pl.TASK_ID]]:
        with pl.manual_scope():
            result = pl.submit(self.kernel, {args})
            return result
""")
    function = program.get_function("main")
    assert function is not None
    assert ir.returned_param_indices(function, program) == [None]
    assert ir.delivered_param_indices(function, program) == [1 if supplied else None, 0, None]


def test_materialized_submit_gap_does_not_alias_context_suffix():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            data: pld.DistributedTensor[[4], pl.FP32],
            out: pl.Out[pl.Tensor[[4], pl.FP32]],
        ) -> pl.Tensor[[4], pl.FP32]:
            return out

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, data: pld.DistributedTensor[[4], pl.FP32]
        ) -> pl.Tuple[pl.Tensor[[4], pl.FP32], pl.Scalar[pl.TASK_ID]]:
            with pl.manual_scope():
                result = pl.submit(self.kernel, data)
            return result

    materialized = passes.materialize_dist_tensor_ctx()(passes.derive_call_directions()(Program))
    function = materialized.get_function("main")
    kernel = materialized.get_function("kernel")
    assert function is not None and kernel is not None
    assert len(function.params) == 2
    assert len(kernel.params) == 3
    # Param 1 of the kernel is an omitted Out. Arg 1 is instead the appended
    # CommCtx, so direct positional indexing would invent caller provenance.
    assert ir.delivered_param_indices(function, materialized) == [None, None]


@pytest.mark.parametrize("different", [False, True])
@pytest.mark.parametrize("kind", ["AIV", "Orchestration"])
def test_strict_host_returns_and_device_branch_consensus(kind, different):
    tail = "second" if different else "first"
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.{kind})
    def main(self, first: pl.InOut[pl.Tensor[[64], pl.FP32]],
             second: pl.InOut[pl.Tensor[[64], pl.FP32]],
             flag: pl.Scalar[pl.BOOL]) -> pl.Tensor[[64], pl.FP32]:
        if flag:
            return first
        return {tail}
""")
    function = program.get_function("main")
    assert function is not None
    original = ir.returned_param_indices(function, program)
    if kind == "AIV":
        assert ir.delivered_param_indices(function, program) == [None if different else 0]
    else:
        with pytest.raises(ValueError, match="single terminal return"):
            ir.delivered_param_indices(function, program)
    assert ir.returned_param_indices(function, program) == original


def _tuple_return_program(
    kind: str, signature: str, case: str, first_packed: bool, last_packed: bool
) -> ir.Program:
    fallback_values = {"agree": "first, second", "disagree": "second, second", "unknown": "first, fresh"}[
        case
    ]
    fallback = f"fallback = ({fallback_values})"
    if case == "unknown":
        fallback = f"fresh = pl.create_tensor([4, 16], dtype=pl.FP32)\n        {fallback}"
    first = "packed" if first_packed else "first, second"
    last = "fallback" if last_packed else fallback_values
    return pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.{kind})
    def main(self, first: pl.InOut[pl.Tensor[[4, 16], pl.FP32]],
             second: pl.InOut[pl.Tensor[[4, 16], pl.FP32]],
             flag: pl.Scalar[pl.BOOL]) -> {signature}[
                 pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32]]:
        packed = (first, second)
        if flag:
            return {first}
        {fallback}
        return {last}
""")


@pytest.mark.parametrize("kind", ["AIC", "AIV", "Orchestration"])
@pytest.mark.parametrize("signature", ["pl.Tuple", "tuple"])
@pytest.mark.parametrize("case", ["agree", "disagree", "unknown"])
@pytest.mark.parametrize(
    ("first_packed", "last_packed"), [(True, True), (True, False), (False, True), (False, False)]
)
def test_tuple_return_sites_require_per_element_consensus(kind, signature, case, first_packed, last_packed):
    program = _tuple_return_program(kind, signature, case, first_packed, last_packed)
    function = program.get_function("main")
    assert function is not None
    ordinary = ir.returned_param_indices(function, program)
    if kind == "Orchestration":
        with pytest.raises(ValueError, match="single terminal return"):
            ir.delivered_param_indices(function, program)
    else:
        # Each slot needs consensus independently: one unknown or conflicting
        # element must not discard the proven identity of the other element.
        expected = {"agree": [0, 1], "disagree": [None, 1], "unknown": [0, None]}[case]
        assert ir.delivered_param_indices(function, program) == expected
    assert ir.returned_param_indices(function, program) == ordinary


@pytest.mark.parametrize("signature", ["pl.Tuple", "tuple"])
@pytest.mark.parametrize(
    ("first_packed", "last_packed"), [(True, True), (True, False), (False, True), (False, False)]
)
def test_default_pipeline_accepts_equivalent_return_forms(
    ascend_backend, signature, first_packed, last_packed
):
    program = _tuple_return_program("AIV", signature, "agree", first_packed, last_packed)
    lowered = PassManager.get_strategy(OptimizationStrategy.Default).run_passes(program)
    namespace = {}
    exec(torch_codegen(lowered), namespace)  # noqa: S102
    first = torch.ones((4, 16))
    second = torch.full_like(first, 2.0)
    for flag in (False, True):
        result = namespace["main"](first, second, flag)
        assert isinstance(result, tuple) and len(result) == 2
        torch.testing.assert_close(result[0], first)
        torch.testing.assert_close(result[1], second)


@pytest.mark.parametrize("signature", ["pl.Tuple", "tuple"])
def test_terminal_flat_return_operands_match_declared_slots(signature):
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[4, 16], pl.FP32], b: pl.Tensor[[4, 16], pl.FP32]) -> {signature}[
        pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32]]:
        return a, b
""")
    function = program.get_function("main")
    assert function is not None
    assert ir.delivered_param_indices(function, program) == [0, 1]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("nested", [False, True])
def test_single_delivered_slot_keeps_its_tuple_nesting(packed, nested):
    element_type = "pl.Tuple[pl.Tensor[[4, 16], pl.FP32]]" if nested else "pl.Tensor[[4, 16], pl.FP32]"
    payload = "inner" if nested else "a"
    returned = "result" if packed else f"({payload},)"
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[4, 16], pl.FP32]) -> pl.Tuple[{element_type}]:
        inner = (a,)
        result = ({payload},)
        return {returned}
""")
    function = program.get_function("main")
    assert function is not None
    # A constructed nested tuple is one whole delivered value, not its tensor
    # leaf. One ReturnStmt operand alone cannot distinguish flat from packed.
    assert ir.delivered_param_indices(function, program) == ([None] if nested else [0])


def test_incompatible_nested_return_layout_stays_unknown():
    program = pl.parse_program("""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[4, 16], pl.FP32], b: pl.Tensor[[4, 16], pl.FP32]) -> pl.Tuple[
        pl.Tuple[pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32]], pl.Tensor[[4, 16], pl.FP32]]:
        nested = (a, b)
        return nested
""")
    function = program.get_function("main")
    assert function is not None
    # The apparent two elements belong to the nested value. They cannot stand
    # in for the declared outer tuple's two slots merely because counts agree.
    assert ir.delivered_param_indices(function, program) == [None, None]


def test_nested_tuple_elements_are_not_recursively_flattened():
    program = pl.parse_program("""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[4, 16], pl.FP32],
             b: pl.Tensor[[4, 16], pl.FP32]) -> pl.Tuple[
                 pl.Tuple[pl.Tensor[[4, 16], pl.FP32], pl.Tensor[[4, 16], pl.FP32]],
                 pl.Tensor[[4, 16], pl.FP32]]:
        nested = (a, b)
        packed = (nested, b)
        return packed
""")
    function = program.get_function("main")
    assert function is not None
    assert ir.delivered_param_indices(function, program) == [None, 1]


@pytest.mark.parametrize("bound", [False, True])
def test_delivered_query_does_not_erase_store_during_normalization(bound):
    returned = (
        "written = pl.store(tile, [0, 0], out)\n        return written"
        if bound
        else "return pl.store(tile, [0, 0], out)"
    )
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, source: pl.Tensor[[4, 16], pl.FP32],
               out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]) -> pl.Tensor[[4, 16], pl.FP32]:
        tile = pl.load(source, [0, 0], [4, 16])
        {returned}

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, source: pl.Tensor[[4, 16], pl.FP32],
             out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]) -> pl.Tensor[[4, 16], pl.FP32]:
        return self.kernel(source, out)
""")
    kernel = program.get_function("kernel")
    assert kernel is not None
    assert ir.returned_param_indices(kernel, program) == [1 if bound else None]
    assert ir.delivered_param_indices(kernel, program) == [1]
    assert ir.returned_param_indices(kernel, program) == [1 if bound else None]
    normalized = passes.normalize_return_order()(program)
    namespace = {}
    exec(torch_codegen(normalized), namespace)  # noqa: S102
    source = torch.full((4, 16), 7.0)
    out = torch.zeros_like(source)
    result = namespace["main"](source, out)
    torch.testing.assert_close(result, source)
    # The observable store matters even when the caller ignores the return.
    torch.testing.assert_close(out, source)


@pytest.mark.parametrize("wrapper_kind", ["Group", "Spmd"])
@pytest.mark.parametrize("arity", [1, 2])
def test_implicit_tuple_wrapper_does_not_reuse_whole_parameter_identity(wrapper_kind, arity):
    # Ordinary return slots can alias a whole tuple parameter. That proof does
    # not identify any delivered element as the complete tuple parameter.
    tile = "pl.Tensor[[4, 16], pl.FP32]"
    tuple_type = f"pl.Tuple[{', '.join([tile] * arity)}]"
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def inner(self, pair: {tuple_type}) -> {tuple_type}:
        return pair
    @pl.function(type=pl.FunctionType.{wrapper_kind})
    def implicit(self, pair: {tuple_type}) -> {tuple_type}:
        self.inner(pair)
    @pl.function(type=pl.FunctionType.{wrapper_kind})
    def explicit(self, pair: {tuple_type}) -> {tuple_type}:
        return self.inner(pair)
""")
    before = program.as_python()
    implicit = program.get_function("implicit")
    explicit = program.get_function("explicit")
    assert implicit is not None and explicit is not None
    assert ir.returned_param_indices(implicit, program) == [0]
    assert ir.delivered_param_indices(implicit, program) == [None] * arity
    assert ir.delivered_param_indices(explicit, program) == [None] * arity
    assert ir.returned_param_indices(implicit, program) == [0]
    assert program.as_python() == before


@pytest.mark.parametrize("wrapper_kind", ["Group", "Spmd"])
def test_implicit_scalar_wrapper_retains_complete_parameter_identity(wrapper_kind):
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def inner(self, value: pl.Scalar[pl.INT32]) -> pl.Scalar[pl.INT32]:
        return value
    @pl.function(type=pl.FunctionType.{wrapper_kind})
    def wrapper(self, value: pl.Scalar[pl.INT32]) -> pl.Scalar[pl.INT32]:
        self.inner(value)
""")
    wrapper = program.get_function("wrapper")
    assert wrapper is not None
    assert ir.returned_param_indices(wrapper, program) == [0]
    assert ir.delivered_param_indices(wrapper, program) == [0]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
