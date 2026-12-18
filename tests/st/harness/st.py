# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""How a system test declares its cases.

A case must be a **collection-time value**, not a statement inside the test
body, and its declaration must perform zero PyTorch tensor allocations or
computations during ``pytest`` collection::

    import pypto.language as pl
    from harness import st
    from examples.basics.elementwise import tile_add_128   # @pl.jit

    @st.cases(
        st.case(
            tile_add_128,
            inputs={
                "a": st.randn((128, 128), pl.FP32, seed=0),
                "b": st.randn((128, 128), pl.FP32, seed=1),
                "c": st.zeros((128, 128), pl.FP32),
            },
            golden=lambda t: t["a"] + t["b"],
        ),
    )
    def test_tile_add(case_run):
        case_run.assert_passed()

``st.cases`` is a thin wrapper over ``pytest.mark.parametrize``, so the case
object lands in ``item.callspec.params["_st_case"]`` and the harness reads it
directly without executing PyTorch code at collection time or under
``--codegen-only``.
"""

from collections.abc import Callable, Iterator, Sequence
from pathlib import Path
from typing import Any

import pytest
import torch
from pypto.jit import JITFunction
from pypto.pypto_core import ir as _ir
from pypto.runtime.runner import RunConfig, RunResult

from harness.core.case import Case, from_legacy
from harness.core.kernel_source import (
    IRKernel,
    JitKernel,
    ProgramKernel,
    TensorDescriptor,
    make_arange_descriptor,
    make_empty_descriptor,
    make_full_descriptor,
    make_ones_descriptor,
    make_rand_descriptor,
    make_randint_descriptor,
    make_randn_descriptor,
    make_tensor_descriptor,
    make_zeros_descriptor,
)


def tensor(
    shape: Sequence[int] | int,
    dtype: Any,
    init: int | float | bool | Callable[[], torch.Tensor] | None = None,
) -> TensorDescriptor:
    """Declare a zero-allocation tensor descriptor with optional constant or lazy callable *init*."""
    return make_tensor_descriptor(shape, dtype, init=init)


def randn(shape: Sequence[int] | int, dtype: Any, *, seed: int = 0) -> TensorDescriptor:
    """Declare a deterministic standard-normal tensor materialized lazily via a local ``Generator``."""
    return make_randn_descriptor(shape, dtype, seed=seed)


def rand(shape: Sequence[int] | int, dtype: Any, *, seed: int = 0) -> TensorDescriptor:
    """Declare a deterministic uniform ``[0, 1)`` tensor materialized lazily via a local ``Generator``."""
    return make_rand_descriptor(shape, dtype, seed=seed)


def randint(
    low: int,
    high: int,
    shape: Sequence[int] | int,
    dtype: Any,
    *,
    seed: int = 0,
) -> TensorDescriptor:
    """Declare a deterministic integer/cast tensor in ``[low, high)`` materialized lazily."""
    return make_randint_descriptor(low, high, shape, dtype, seed=seed)


def zeros(shape: Sequence[int] | int, dtype: Any) -> TensorDescriptor:
    """Declare a zero-initialized tensor descriptor."""
    return make_zeros_descriptor(shape, dtype)


def ones(shape: Sequence[int] | int, dtype: Any) -> TensorDescriptor:
    """Declare a one-initialized tensor descriptor."""
    return make_ones_descriptor(shape, dtype)


def full(shape: Sequence[int] | int, fill_value: int | float | bool, dtype: Any) -> TensorDescriptor:
    """Declare a constant-filled tensor descriptor."""
    return make_full_descriptor(shape, fill_value, dtype)


def empty(shape: Sequence[int] | int, dtype: Any) -> TensorDescriptor:
    """Declare an uninitialized tensor descriptor allocated only at materialization time."""
    return make_empty_descriptor(shape, dtype)


def arange(
    *bounds: int | float,
    dtype: Any,
    shape: Sequence[int] | int | None = None,
) -> TensorDescriptor:
    """Declare a 1-D or reshaped ``arange`` tensor descriptor without collection-time allocation."""
    return make_arange_descriptor(*bounds, dtype=dtype, shape=shape)


def case(  # noqa: PLR0913 -- 7-parameter pure workload, golden, and validation contract
    kernel: Any,
    *,
    inputs: Any = None,
    name: str | None = None,
    golden: Any | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-5,
    compare: Any | None = None,
) -> Case:
    """Build one :class:`~harness.core.case.Case`.

    A ``Case`` describes only the workload and its numerical truth. Target
    platforms, compilation knobs, and runtime DFX diagnostics belong on pytest
    markers (``@pytest.mark.platforms(...)``, ``@pytest.mark.compile(...)``,
    ``@pytest.mark.dfx(...)``).

    Args:
        kernel: ``@pl.jit`` function, ``@pl.program`` class / factory, or ``ir.Program``.
        inputs: Named lazy input specification:
            - ``dict`` mapping parameter names (or tuple keys of correlated names)
              to :class:`TensorDescriptor`, zero-arg callables, or scalar/constexpr values;
            - zero-arg ``callable`` evaluated once at materialization time returning a ``dict``
              keyed by parameter name;
            - ``None`` when all parameter shapes and dtypes are annotated in the kernel signature.
        name: Case identity -- the artifact cache key and the parametrize id.
            Defaults to a deterministic name derived from the kernel and static inputs.
        golden: Called once in the parent with every tensor by name; returns
            the output tensor, a dict of output name to tensor, or ``None``
            after mutating in place.
        rtol: Relative tolerance for the default elementwise comparison.
        atol: Absolute tolerance for the default elementwise comparison.
        compare: Replace the elementwise comparison with ``compare(actual, expected)``.

    Returns:
        The case, ready to hand to :func:`cases`.
    """
    if isinstance(kernel, JITFunction):
        source: JitKernel | IRKernel | ProgramKernel = JitKernel(kernel, inputs=inputs)
    elif isinstance(kernel, _ir.Program):
        prog_name = name or (getattr(kernel, "name", None) or None)
        if prog_name is None:
            raise ValueError("st.case(ir.Program) needs an explicit name= -- a Program carries none")
        source = IRKernel(kernel, name=prog_name)
    else:
        source = ProgramKernel(kernel, name=name, inputs=inputs)

    return Case(
        kernel=source,
        name=name or source.cache_id(),
        inputs=inputs,
        golden=golden,
        rtol=rtol,
        atol=atol,
        compare=compare,
    )


def _unwrap_entry(entry: Any) -> tuple[Case, str]:
    """Return ``(case, id)`` for one :func:`cases` entry."""
    if isinstance(entry, Case):
        return entry, entry.name
    values = getattr(entry, "values", None)
    if values is not None and hasattr(entry, "marks"):
        if len(values) != 1 or not isinstance(values[0], Case):
            raise ValueError(
                "st.cases(): pytest.param(...) must wrap exactly one Case, got "
                f"{[type(v).__name__ for v in values]}"
            )
        return values[0], entry.id or values[0].name
    raise TypeError(
        f"st.cases(): expected a Case or pytest.param(Case, marks=...), got {type(entry).__name__}"
    )


def cases(*entries: Any) -> Any:
    """Parametrize a test over *entries*, one item per case."""
    if not entries:
        raise ValueError("st.cases() needs at least one case")
    unwrapped = [_unwrap_entry(e) for e in entries]
    names = [c.name for c, _ in unwrapped]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(
            f"st.cases(): duplicate case name(s) {duplicates}; names must be unique within a run"
        )
    return pytest.mark.parametrize("_st_case", list(entries), ids=[i for _, i in unwrapped])


def precompile(*entries: Case) -> Any:
    """Register one or more :class:`Case` objects for card-free Stage 1 precompilation."""
    if not entries:
        raise ValueError("st.precompile() needs at least one case")
    for entry in entries:
        if not isinstance(entry, Case):
            raise TypeError(f"st.precompile(): expected Case instances, got {type(entry).__name__}")
    names = [entry.name for entry in entries]
    duplicates = sorted({n for n in names if names.count(n) > 1})
    if duplicates:
        raise ValueError(
            f"st.precompile(): duplicate case name(s) {duplicates}; names must be unique within a run"
        )
    mark = pytest.Mark("_st_precompile", entries, {}, _ispytest=True)
    return pytest.MarkDecorator(mark, _ispytest=True)


def rel_err_under(limit: float) -> Any:
    """A :func:`case` ``compare=`` that bounds the Frobenius relative error."""

    def compare(actual: dict[str, Any], expected: dict[str, Any]) -> None:
        for name, got in actual.items():
            reference = expected[name].float()
            rel_err = ((got.float() - reference).norm() / reference.norm()).item()
            assert rel_err < limit, f"{name}: Frobenius rel_err {rel_err:.3e} exceeds {limit}"

    return compare


class CaseRun:
    """What a test asserts on after its case has run."""

    __test__ = False  # not a pytest test class

    def __init__(
        self,
        case: Case,
        result: RunResult,
        config: RunConfig | None = None,
        *,
        stages: tuple[str, ...] = ("compile", "execute", "validate"),
        runner: Any | None = None,
    ) -> None:
        self.case = case
        self.result = result
        self.config = config
        self._stages = stages
        self._runner = runner
        self._compiled_program: Any | None = None

    @property
    def passed(self) -> bool:
        return self.result.passed

    @property
    def error(self) -> str | None:
        return self.result.error

    @property
    def compiled(self) -> Any:
        """Ready-to-dispatch ``CompiledProgram`` or ``DistributedCompiledProgram`` for Stage-1-only runs."""
        if "execute" in self._stages:
            raise AssertionError(
                "case_run.compiled is only available under @pytest.mark.stages('compile'); "
                "Stage 2 already executed automatically."
            )
        if not self.passed:
            raise AssertionError(f"{self.case.name} failed: {self.error}")
        if self._compiled_program is None:
            if self._runner is None:
                raise AssertionError(f"{self.case.name}: CaseRun has no TestRunner bound for Stage 1 compile")
            self._compiled_program = self._runner.compile(self.case)
        return self._compiled_program

    @property
    def work_dir(self) -> Path:
        """The compiled/execution artifact directory for this case run."""
        from harness.core.test_runner import artifact_work_dir  # noqa: PLC0415

        if "execute" not in self._stages:
            result_dir = getattr(self.result, "_work_dir", None)
            if isinstance(result_dir, Path):
                return result_dir
        resolved = artifact_work_dir(self.case)
        if resolved is not None:
            return resolved
        result_dir = getattr(self.result, "_work_dir", None)
        if isinstance(result_dir, Path):
            return result_dir
        raise AssertionError(
            f"{self.case.name}: no artifact directory available after running the case. "
            "Run the case through CaseRun / TestRunner.run() before reading case_run.work_dir."
        )

    def dfx(self, relpath: str) -> Path:
        """Path to one file this run's DFX collection wrote, asserted to exist."""
        from pypto.runtime.runner import _dfx_file  # noqa: PLC0415

        prefix = self.work_dir / "dfx_outputs"
        path = _dfx_file(prefix, relpath)
        if path is None:
            parts = Path(relpath).parts
            if len(parts) >= 3 and (prefix / parts[0] / parts[1]).is_dir():
                path = _dfx_file(prefix / parts[0] / parts[1], str(Path(*parts[2:])))
        assert path is not None, (
            f"{self.case.name}: expected DFX output at {prefix / relpath}. "
            "Mark the test with @pytest.mark.dfx(...) (or pass --enable-chip-swimlane / --dump-args) "
            "to collect it."
        )
        return path

    def swimlane(self) -> dict[str, Any]:
        """This run's chip swimlane record, read through the runtime's converter."""
        from harness.swimlane import read_swimlane  # noqa: PLC0415

        return read_swimlane(self.dfx("chip_swimlane_records.json"))

    def assert_passed(self) -> None:
        """Fail the test with the harness's own error when the case did not pass."""
        assert self.passed, f"{self.case.name} failed: {self.error}"

    def __repr__(self) -> str:
        return f"CaseRun({self.case.name!r}, passed={self.passed})"


@pytest.fixture
def case_run(_st_case: Case, test_runner: Any, test_config: RunConfig) -> CaseRun:
    """Run the item's selected stages (compile -> execute -> validate) and return its :class:`CaseRun`."""
    from harness.core.test_runner import get_current_item_stages  # noqa: PLC0415

    stages: tuple[str, ...] = (
        getattr(test_config, "_stages", None)
        or get_current_item_stages()
        or (("compile",) if test_config.codegen_only else ("compile", "execute", "validate"))
    )
    if stages == ("compile",):
        return CaseRun(
            _st_case,
            test_runner.compile_stage1(_st_case),
            config=test_config,
            stages=stages,
            runner=test_runner,
        )
    if stages == ("compile", "execute"):
        return CaseRun(
            _st_case,
            test_runner.run(_st_case, validate=False),
            config=test_config,
            stages=stages,
        )
    return CaseRun(
        _st_case,
        test_runner.run(_st_case, validate=True),
        config=test_config,
        stages=stages,
    )


@pytest.fixture
def case_handle(case_run: CaseRun, test_config: RunConfig) -> Iterator[Callable[..., Any] | None]:
    """Bind a single-chip compile-stage case for repeated calls with test-supplied inputs."""
    from harness.worker_lease import register_case_with_lease  # noqa: PLC0415

    case_run.assert_passed()
    if test_config.codegen_only:
        yield None
        return
    with register_case_with_lease(case_run.compiled, test_config) as handle:
        yield handle


__all__ = [
    "Case",
    "CaseRun",
    "TensorDescriptor",
    "arange",
    "case",
    "case_handle",
    "case_run",
    "cases",
    "empty",
    "from_legacy",
    "full",
    "ones",
    "precompile",
    "rand",
    "randint",
    "randn",
    "rel_err_under",
    "tensor",
    "zeros",
]
