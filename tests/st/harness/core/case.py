# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A test case as a value.

``PTOTestCase`` welds three unrelated questions into one abstract base class —
where the IR comes from, what the data and golden are, and how it executes.
A ``Case`` separates them: it *composes* a
:class:`~harness.core.kernel_source.KernelSource` with a tensor list and a
golden callable, and says nothing at all about execution.  The harness decides
that.

The golden is an ordinary Python callable — a lambda or a closure is fine.
That works because the golden runs in the **parent** process during
pre-compilation and its result is persisted to ``data/out/*.pt``; the batched
device run in the task-submit child only compares against those files (see
``_write_golden_for_test_case`` and ``pypto.runtime.runner``). Nothing about
the golden has to survive a process boundary.

A ``Case`` implements the same duck-typed surface the compile pipeline already
calls on a ``PTOTestCase``, so it flows through the existing pipeline
unchanged. That is deliberate: the pipeline was never the thing that required
subclassing.
"""

from dataclasses import dataclass, field, replace
from typing import Any

import torch
from pypto.ir.pass_manager import OptimizationStrategy
from pypto.pypto_core.passes import MemoryPlanner
from pypto.runtime.runner import DfxOptions, RunConfig
from pypto.runtime.tensor_spec import ScalarSpec

from harness.core.harness import ALL_PLATFORM_IDS, PTOTestCase, TensorSpec
from harness.core.kernel_source import IRKernel, JitKernel, KernelSource, ProgramKernel

# Sentinel distinguishing an omitted bind_item() keyword (preserve existing binding)
# from an explicit None override (e.g. @pytest.mark.compile(memory_planner=None),
# which authoritatively resets the planner and disables session-planner fallback).
_UNSET: Any = object()


@dataclass(eq=False)
class Case:
    """One executable system-test case (pure workload and numerical truth).

    Attributes:
        kernel: Where the IR comes from — a :class:`JitKernel`,
            :class:`ProgramKernel`, or :class:`IRKernel`.
        name: Identity of the case. Used for the artifact cache key and the
            pytest parametrize id, so it must be unique within a run.
        tensors: The case's tensors. ``None`` asks the kernel source to derive
            them, which :class:`JitKernel` can do from its sample arguments.
        golden: Called once in the parent process with a dict of all tensors by
            name. It returns the single output tensor, a dict of output name
            to tensor, or ``None`` after mutating *tensors* in place.
            ``None`` means the case has no golden (a compile-only case).
        scalars: Scalar TaskArg slots, appended after all tensor slots.
        rtol / atol: Comparison tolerance for the default elementwise check,
            applied in the parent after the device run persists its actual
            outputs. Ignored when *compare* is set.
        compare: Replace the elementwise check entirely. Called in the parent
            with ``(actual, expected)`` — both dicts of output name to tensor,
            read back from ``data/actual`` and ``data/out`` — and raises
            ``AssertionError`` to fail the case, exactly as the test's own
            ``assert`` did before it became a case.
    """

    kernel: KernelSource
    name: str
    tensors: list[TensorSpec] | None = None
    golden: Any | None = None
    scalars: list[ScalarSpec] = field(default_factory=list)
    rtol: float = 1e-5
    atol: float = 1e-5
    compare: Any | None = None
    _bound_platform: str | None = field(default=None, init=False, repr=False)
    _bound_strategy: OptimizationStrategy = field(
        default=OptimizationStrategy.Default, init=False, repr=False
    )
    _bound_memory_planner: MemoryPlanner | None = field(default=None, init=False, repr=False)
    _bound_memory_planner_explicit: bool = field(default=False, init=False, repr=False)
    _bound_l0c_double_buffer: bool | None = field(default=None, init=False, repr=False)
    _bound_enable_buffer_ir: bool = field(default=True, init=False, repr=False)
    _is_legacy: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.kernel, (JitKernel, ProgramKernel, IRKernel)):
            raise TypeError(
                f"Case '{self.name}': kernel must be a JitKernel / ProgramKernel / IRKernel, "
                f"got {type(self.kernel).__name__}"
            )
        if self.tensors is None:
            self.tensors = self.kernel.tensor_specs()
        if self.tensors is None:
            raise ValueError(
                f"Case '{self.name}': no tensors. {self.kernel!r} cannot derive them "
                "(a @pl.program source never can, and a JitKernel needs a sample tensor for "
                "every tensor parameter), so pass tensors=[TensorSpec(...), ...]."
            )
        outputs = [t for t in self.tensors if t.is_output]
        if not outputs:
            raise ValueError(
                f"Case '{self.name}': no output tensor. Mark the result with is_output=True, "
                "or annotate the kernel parameter pl.Out[...] / pl.InOut[...] so it is derived."
            )
        if self.compare is not None and not callable(self.compare):
            raise TypeError(
                f"Case '{self.name}': compare must be callable as compare(actual, expected), "
                f"got {type(self.compare).__name__}"
            )
        self.config = RunConfig(rtol=self.rtol, atol=self.atol)

    # -- KernelSource / data ------------------------------------------------

    @property
    def tensor_specs(self) -> list[TensorSpec]:
        """The case's tensors (pipeline surface; mirrors ``PTOTestCase``)."""
        assert self.tensors is not None  # established in __post_init__
        return self.tensors

    @property
    def scalar_specs(self) -> list[ScalarSpec]:
        return self.scalars

    @property
    def platform(self) -> str | None:
        """The runtime-bound platform for this matrix variant, or ``None`` if unbound."""
        return self._bound_platform

    def get_name(self) -> str:
        return self.name

    def get_program(self) -> Any:
        return self.kernel.build_program()

    def get_strategy(self) -> OptimizationStrategy:
        return self._bound_strategy

    def get_memory_planner(self) -> MemoryPlanner | None:
        return self._bound_memory_planner

    def get_enable_pypto_l0c_double_buffer(self) -> bool | None:
        return self._bound_l0c_double_buffer

    def get_enable_buffer_ir(self) -> bool:
        return self._bound_enable_buffer_ir

    def get_platform(self) -> str | None:
        return self._bound_platform

    def bind_platform(self, platform: str) -> None:
        """Bind *platform* unless a platform was already bound."""
        if platform not in ALL_PLATFORM_IDS:
            raise ValueError(f"Unknown platform '{platform}'. Expected one of {ALL_PLATFORM_IDS}.")
        if self._bound_platform is None:
            self._bound_platform = platform

    def _clone(self) -> "Case":
        bound = replace(self)
        # dataclasses.replace() skips init=False fields and resets them to defaults,
        # so copy every harness-bound field (including _bound_memory_planner_explicit)
        # explicitly onto the clone.
        bound._bound_platform = self._bound_platform
        bound._bound_strategy = self._bound_strategy
        bound._bound_memory_planner = self._bound_memory_planner
        bound._bound_memory_planner_explicit = self._bound_memory_planner_explicit
        bound._bound_l0c_double_buffer = self._bound_l0c_double_buffer
        bound._bound_enable_buffer_ir = self._bound_enable_buffer_ir
        bound._is_legacy = self._is_legacy
        return bound

    def for_platform(self, platform: str) -> "Case":
        """Return a clone of this case bound to *platform*, preserving existing compile bindings."""
        if platform not in ALL_PLATFORM_IDS:
            raise ValueError(f"Unknown platform '{platform}'. Expected one of {ALL_PLATFORM_IDS}.")
        bound = self._clone()
        bound._bound_platform = platform
        return bound

    def bind_item(
        self,
        platform: str,
        *,
        strategy: OptimizationStrategy | None | Any = _UNSET,
        memory_planner: MemoryPlanner | None | Any = _UNSET,
        enable_pypto_l0c_double_buffer: bool | None | Any = _UNSET,
        enable_buffer_ir: bool | Any = _UNSET,
    ) -> "Case":
        """Return a clone bound to an item's resolved platform and ``@pytest.mark.compile`` knobs."""
        if platform not in ALL_PLATFORM_IDS:
            raise ValueError(f"Unknown platform '{platform}'. Expected one of {ALL_PLATFORM_IDS}.")
        bound = self._clone()
        bound._bound_platform = platform
        if strategy is not _UNSET:
            if strategy is None:
                bound._bound_strategy = OptimizationStrategy.Default
            elif isinstance(strategy, OptimizationStrategy):
                bound._bound_strategy = strategy
            else:
                raise TypeError(
                    f"Case '{self.name}': strategy must be an OptimizationStrategy or None, "
                    f"got {type(strategy).__name__}"
                )
        if memory_planner is not _UNSET:
            if memory_planner is not None and not isinstance(memory_planner, MemoryPlanner):
                raise TypeError(
                    f"Case '{self.name}': memory_planner must be a MemoryPlanner or None, "
                    f"got {type(memory_planner).__name__}"
                )
            bound._bound_memory_planner = memory_planner
            # Explicit None is an authoritative planner reset that disables the
            # session --memory-planner fallback; omission (_UNSET) leaves this
            # flag untouched so existing binding precedence is preserved.
            bound._bound_memory_planner_explicit = True
        if enable_pypto_l0c_double_buffer is not _UNSET:
            if enable_pypto_l0c_double_buffer is not None and not isinstance(
                enable_pypto_l0c_double_buffer, bool
            ):
                raise TypeError(
                    f"Case '{self.name}': enable_pypto_l0c_double_buffer must be a bool or None, "
                    f"got {type(enable_pypto_l0c_double_buffer).__name__}"
                )
            bound._bound_l0c_double_buffer = enable_pypto_l0c_double_buffer
        if enable_buffer_ir is not _UNSET:
            if not isinstance(enable_buffer_ir, bool):
                raise TypeError(
                    f"Case '{self.name}': enable_buffer_ir must be a bool, "
                    f"got {type(enable_buffer_ir).__name__}"
                )
            bound._bound_enable_buffer_ir = enable_buffer_ir
        return bound

    # -- golden -------------------------------------------------------------

    def compute_expected(
        self, tensors: dict[str, torch.Tensor], params: dict[str, Any] | None = None
    ) -> None:
        """Write the expected outputs into *tensors*, in place.

        Adapts the case's ``golden`` callable to the in-place contract the
        pipeline uses. Runs in the parent process, so the callable may close
        over anything.
        """
        del params  # the golden closes over what it needs; no params channel
        if self.golden is None:
            raise ValueError(
                f"Case '{self.name}' has no golden, so its outputs cannot be validated. "
                "Pass golden=... , or route the case through a compile-only check."
            )
        produced = self.golden(tensors)
        if produced is None:
            return  # the callable mutated *tensors* itself
        output_names = [t.name for t in self.tensor_specs if t.is_output]
        if isinstance(produced, torch.Tensor):
            if len(output_names) != 1:
                raise ValueError(
                    f"Case '{self.name}': golden returned one tensor but the kernel has "
                    f"{len(output_names)} outputs {output_names}. Return a dict keyed by output name."
                )
            tensors[output_names[0]][:] = produced.to(tensors[output_names[0]].dtype)
            return
        if isinstance(produced, dict):
            unknown = sorted(set(produced) - set(output_names))
            if unknown:
                raise ValueError(
                    f"Case '{self.name}': golden returned unknown output(s) {unknown}. "
                    f"Kernel outputs are {output_names}."
                )
            missing = sorted(set(output_names) - set(produced))
            if missing:
                raise ValueError(
                    f"Case '{self.name}': golden did not produce output(s) {missing}. "
                    f"Kernel outputs are {output_names}."
                )
            for out_name, value in produced.items():
                tensors[out_name][:] = value.to(tensors[out_name].dtype)
            return
        raise TypeError(
            f"Case '{self.name}': golden returned {type(produced).__name__}; expected a torch.Tensor, "
            "a dict of output name -> tensor, or None after mutating the tensors in place."
        )

    def __repr__(self) -> str:
        return f"Case({self.name!r}, {self.kernel!r})"


def _legacy_memory_planner(test_case: PTOTestCase) -> MemoryPlanner | None:
    """Return the planner a legacy case selects, by the harness's own precedence.

    ``_resolve_case_memory_planner`` reads two channels: ``get_memory_planner()``
    first, then a planner carried on the case's own ``RunConfig``. A ``Case``
    rebuilds that ``RunConfig`` from ``rtol`` / ``atol`` alone, so the second
    channel has to be folded into the first here or the wrapped case would
    silently fall through to the session planner.
    """
    planner = test_case.get_memory_planner()
    if planner is not None:
        return planner
    return getattr(getattr(test_case, "config", None), "memory_planner", None)


def _legacy_dfx_options(test_case: PTOTestCase) -> DfxOptions | None:
    """Return any enabled per-case DFX options carried by a legacy ``PTOTestCase``."""
    getter = getattr(test_case, "get_dfx_options", None)
    if callable(getter):
        dfx = getter()
        if isinstance(dfx, DfxOptions) and dfx.any():
            return dfx
    cfg_dfx_fn = getattr(getattr(test_case, "config", None), "dfx_options", None)
    if callable(cfg_dfx_fn):
        cfg_dfx = cfg_dfx_fn()
        if isinstance(cfg_dfx, DfxOptions) and cfg_dfx.any():
            return cfg_dfx
    return None


def from_legacy(test_case: PTOTestCase) -> Case:
    """Wrap an existing ``PTOTestCase`` instance as a :class:`Case`.

    Lets existing ``PTOTestCase`` files move to the collection-time declaration
    (``st.cases(...)``) without rewriting their bodies: the case keeps its own
    ``get_program`` / ``define_tensors`` / ``compute_expected``, and its legacy
    compile settings seed the initial ``_bound_*`` defaults (which any explicit
    ``@pytest.mark.compile(...)`` on the test item still overrides). Platform
    filtering and DFX are governed exclusively by pytest markers
    (``@pytest.mark.platforms(...)``, ``@pytest.mark.dfx(...)``).

    Raises:
        ValueError: If *test_case* encodes enabled DFX options directly on the
            case instead of via ``@pytest.mark.dfx(...)``.
    """
    legacy_dfx = _legacy_dfx_options(test_case)
    if legacy_dfx is not None:
        raise ValueError(
            f"PTOTestCase '{test_case.get_name()}' carries DFX options {legacy_dfx}; "
            "declare @pytest.mark.dfx(...) on the test instead."
        )
    wrapped = Case(
        kernel=ProgramKernel(test_case.get_program, name=test_case.get_name()),
        name=test_case.get_name(),
        tensors=list(test_case.tensor_specs),
        golden=lambda tensors: test_case.compute_expected(tensors),
        scalars=list(test_case.scalar_specs),
        rtol=test_case.config.rtol,
        atol=test_case.config.atol,
    )
    wrapped._bound_strategy = test_case.get_strategy()
    wrapped._bound_memory_planner = _legacy_memory_planner(test_case)
    wrapped._bound_l0c_double_buffer = test_case.get_enable_pypto_l0c_double_buffer()
    wrapped._bound_enable_buffer_ir = test_case.get_enable_buffer_ir()
    wrapped._is_legacy = True
    return wrapped


__all__ = ["Case", "from_legacy"]
