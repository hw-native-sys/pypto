# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Device-free tests for the ``st.case`` declaration surface.

Covers the three things a case has to get right before any card is involved:

1. a ``@pl.jit`` kernel and a ``@pl.program`` class produce the *same* compiled
   artifact — the claim that lets one execution path serve both;
2. the tensor list a JIT case derives from its sample arguments matches what a
   hand-written ``define_tensors()`` would have declared;
3. the golden callable is adapted to the pipeline's in-place contract, in every
   return shape it accepts.

Nothing here touches a device, and the compile check is skipped when ``ptoas``
is unavailable.
"""

import ast
import contextlib
import functools
import math
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pypto.language as pl
import pytest
import torch
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.jit.decorator import _ptoas_available, jit
from pypto.pypto_core import ir as _ir
from pypto.pypto_core import passes as _passes
from pypto.pypto_core.passes import MemoryPlanner
from pypto.runtime.runner import DfxOptions, RunConfig, validate_persisted_outputs

from harness import st
from harness.core.case import Case, from_legacy
from harness.core.harness import DataType, PTOTestCase, TensorSpec
from harness.core.kernel_source import JitKernel, ProgramKernel, datatype_from_torch
from harness.core.test_runner import (
    _case_comparator,
    _compare_persisted_outputs,
    _compile_for_cache,
    _resolve_case_memory_planner,
)

M = 16
N = 16


# ---------------------------------------------------------------------------
# The same kernel, authored both ways. Function names match on purpose: they
# are part of the IR, so a naming difference would mask a structural one.
# ---------------------------------------------------------------------------


@jit.incore
def kernel(a: pl.Tensor, out: pl.Out[pl.Tensor]):
    tile_a = pl.load(a, [0, 0], [M, N])
    return pl.store(pl.tile.abs(tile_a), [0, 0], out)


@jit
def orchestrator(a: pl.Tensor, out: pl.Out[pl.Tensor]):
    out = kernel(a, out)
    return out


@pl.program
class AbsProgram:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(
        self,
        a: pl.Tensor[[M, N], pl.FP32],
        out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        tile_a = pl.load(a, [0, 0], [M, N])
        out = pl.store(pl.tile.abs(tile_a), [0, 0], out)
        return out

    @pl.function(type=pl.FunctionType.Orchestration)
    def orchestrator(
        self,
        a: pl.Tensor[[M, N], pl.FP32],
        out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
    ) -> pl.Tensor[[M, N], pl.FP32]:
        out = self.kernel(a, out)
        return out


class AbsLegacyCase(PTOTestCase):
    """The pre-``Case`` way of declaring the very same test."""

    __test__ = False

    def get_name(self) -> str:
        return "abs_legacy"

    def define_tensors(self) -> list[TensorSpec]:
        return [
            TensorSpec("a", [M, N], DataType.FP32, init_value=torch.randn(M, N)),
            TensorSpec("out", [M, N], DataType.FP32, is_output=True),
        ]

    def get_program(self) -> Any:
        return AbsProgram

    def compute_expected(self, tensors: dict[str, torch.Tensor], params=None) -> None:
        tensors["out"][:] = torch.abs(tensors["a"])


@jit.incore
def scaled_kernel(a: pl.Tensor, out: pl.Out[pl.Tensor], scale: float):
    """Abs then scale — gives the declaration surface a scalar to specialize on."""
    return pl.store(pl.tile.abs(pl.load(a, [0, 0], [M, N])) * scale, [0, 0], out)


@jit
def scaled_entry(a: pl.Tensor, out: pl.Out[pl.Tensor], scale: float):
    """Entry over :func:`scaled_kernel`."""
    out = scaled_kernel(a, out, scale)
    return out


def _jit_case(**kwargs: Any) -> Case:
    """A JIT-authored case over the shared ``a`` / ``out`` signature."""
    kwargs.setdefault("name", "abs_jit")
    kwargs.setdefault(
        "inputs",
        {"a": st.randn((M, N), torch.float32, seed=0), "out": st.zeros((M, N), torch.float32)},
    )
    kwargs.setdefault("golden", lambda t: torch.abs(t["a"]))
    return st.case(orchestrator, **kwargs)


# ---------------------------------------------------------------------------


class TestKernelSourceEquivalence:
    """A JIT kernel and a @pl.program class compile to the same thing."""

    def test_same_ir_after_passes(self):
        """The two sources' programs are structurally equal once lowered."""
        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        jit_program = JitKernel(
            orchestrator,
            inputs={"a": st.randn((M, N), pl.FP32), "out": st.zeros((M, N), pl.FP32)},
        ).build_program()
        _ir.assert_structural_equal(pm.run_passes(jit_program), pm.run_passes(AbsProgram))

    @pytest.mark.skipif(not _ptoas_available(), reason="ptoas is required to generate kernel sources")
    def test_same_generated_artifacts(self):
        """Both sources satisfy ``_compile_for_cache`` and emit the same files.

        This is the integration claim: the existing compile task, unchanged,
        accepts a ``Case`` whichever surface authored its kernel.
        """
        produced: dict[str, tuple[list[str], list[str], bool]] = {}
        for label, case_obj in (
            ("jit", _jit_case()),
            (
                "program",
                st.case(
                    AbsProgram,
                    inputs={"a": st.randn((M, N), pl.FP32, seed=0)},
                    name="abs_program",
                    golden=lambda t: torch.abs(t["a"]),
                ),
            ),
        ):
            work_dir = Path(tempfile.mkdtemp(prefix=f"case_decl_{label}_"))
            try:
                _compile_for_cache(case_obj, work_dir, "a2a3", False, False, None)
                produced[label] = (
                    sorted(p.name for p in (work_dir / "kernels").rglob("*.cpp")),
                    sorted(p.name for p in (work_dir / "orchestration").glob("*.cpp")),
                    (work_dir / "golden.py").exists(),
                )
                # The golden ran in this process and was persisted for the child.
                assert (work_dir / "data" / "out" / "out.pt").exists(), (
                    f"{label}: golden outputs were not persisted to data/out/"
                )
            finally:
                shutil.rmtree(work_dir, ignore_errors=True)

        assert produced["jit"][0] == produced["program"][0], "kernel sources differ"
        assert produced["jit"][1] == produced["program"][1], "orchestration sources differ"
        assert produced["jit"][2] and produced["program"][2], "golden.py was not written"

    def test_program_kernel_accepts_a_factory(self):
        """``ProgramKernel`` invokes a plain callable, and passes a class through."""
        assert ProgramKernel(AbsProgram).build_program() is AbsProgram
        assert ProgramKernel(lambda: AbsProgram, name="factory").build_program() is AbsProgram

    def test_jit_kernel_rejects_a_program_class(self):
        """The natural mistake fails with a message naming the right source."""
        with pytest.raises(TypeError, match="Use ProgramKernel"):
            JitKernel(AbsProgram)


class TestDerivedTensorSpecs:
    """A JIT case derives the tensor list its author would have written."""

    def test_matches_the_hand_written_declaration(self):
        derived = _jit_case().tensor_specs
        expected = AbsLegacyCase().define_tensors()
        assert [s.name for s in derived] == [s.name for s in expected]
        assert [s.shape for s in derived] == [s.shape for s in expected]
        assert [s.dtype for s in derived] == [s.dtype for s in expected]
        assert [s.is_output for s in derived] == [s.is_output for s in expected]

    def test_every_tensor_is_seeded_from_its_sample_argument(self):
        """Outputs included — the sample argument is the buffer the test prepared.

        A kernel that accumulates onto its destination (atomic-add, and any
        ``pl.InOut``) reads what it is handed, so the baseline a test fills in
        must reach the device. Deciding from the annotation alone that a
        ``pl.Out`` buffer is scratch would silently zero that baseline and
        compare against a golden that assumed it.
        """
        baseline = torch.full((M, N), 7.0)
        case_obj = st.case(
            orchestrator,
            inputs={
                "a": st.randn((M, N), pl.FP32),
                "out": st.tensor((M, N), pl.FP32, init=lambda: baseline),
            },
            name="abs_seeded_out",
            golden=lambda t: torch.abs(t["a"]),
        )
        specs = {s.name: s for s in case_obj.tensor_specs}
        assert specs["out"].is_output
        seeded = specs["out"].init_value()
        assert torch.equal(seeded, baseline) and seeded is not baseline
        assert specs["a"].init_value is not None

    def test_inout_param_is_an_output_and_keeps_its_input(self):
        """``pl.InOut`` is reported as an output and seeded."""

        @jit.incore
        def accumulate_k(x: pl.Tensor, acc: pl.InOut[pl.Tensor]):
            total = pl.tile.add(pl.load(x, [0, 0], [M, N]), pl.load(acc, [0, 0], [M, N]))
            return pl.store(total, [0, 0], acc)

        @jit
        def accumulate(x: pl.Tensor, acc: pl.InOut[pl.Tensor]):
            acc = accumulate_k(x, acc)
            return acc

        specs = {
            s.name: s
            for s in st.case(
                accumulate,
                inputs={"x": st.randn((M, N), pl.FP32), "acc": st.randn((M, N), pl.FP32, seed=1)},
                name="acc_inout",
                golden=lambda t: t["x"] + t["acc"],
            ).tensor_specs
        }
        assert specs["acc"].is_output and specs["acc"].init_value is not None, "InOut keeps its input"
        assert specs["x"].init_value is not None

    def test_dtype_round_trips(self):
        """Every harness dtype this torch build supports maps back to itself."""
        for member in DataType:
            try:
                torch_dtype = member.torch_dtype
            except ValueError:
                continue  # optional MX dtype this build lacks
            assert datatype_from_torch(torch_dtype).torch_dtype is torch_dtype

    def test_unknown_dtype_names_what_is_available(self):
        with pytest.raises(ValueError, match="No harness DataType for torch dtype"):
            datatype_from_torch(torch.complex64)

    def test_unannotated_jit_without_inputs_is_rejected(self):
        with pytest.raises(ValueError, match="inputs="):
            st.case(orchestrator, name="no_inputs").tensor_specs

    def test_guard_ir_slots_and_codegen_only_skip(self, tmp_path, monkeypatch):
        from harness.core import test_runner as tr  # noqa: PLC0415

        conf = TestPlatformMatrixCollection._conftest()
        with conf._CollectionTorchGuard(Path(__file__)):
            _ = st.randn((M, N), pl.FP32), from_legacy(AbsLegacyCase())
            with pytest.raises(pytest.UsageError, match=r"test_case_declaration\.py:\d+:.*torch\.randn"):
                torch.randn(4)
        with contextlib.closing(conf.pytest_make_collect_report(SimpleNamespace(path=Path(__file__)))) as gen:
            next(gen)
            with pytest.raises(pytest.UsageError, match=r"torch\.randn"):
                torch.randn(2)

        auto_specs = {s.name: s for s in st.case(AbsProgram, name="auto_ir").tensor_specs}
        assert (
            not auto_specs["a"].is_output
            and auto_specs["out"].is_output
            and auto_specs["out"].init_value is None
        )

        @jit.incore
        def _u32_k(x: pl.Tensor[[M, N], pl.UINT32], out: pl.Out[pl.Tensor[[M, N], pl.UINT32]]):
            return pl.store(pl.load(x, [0, 0], [M, N]), [0, 0], out)

        @jit
        def _u32_orch(
            x: pl.Tensor[[M, N], pl.UINT32],
            scale: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[M, N], pl.UINT32]],
        ):
            return _u32_k(x, out)

        c = st.case(
            _u32_orch, inputs={("x",): lambda: (torch.ones((M, N), dtype=torch.int32),), "scale": 2.5}
        )
        assert [(s.name, s.dtype, s.is_output) for s in c.tensor_specs] == [
            ("x", DataType.INT32, False),
            ("out", DataType.UINT32, True),
        ]
        assert [(s.name, s.value, s.ctype) for s in c.scalar_specs] == [("scale", 2.5, "float")]

        def _fake_compile(_tc: Any, _prog: Any, *, output_dir: str | Path, **_kw: Any) -> None:
            for rel in ("kernels/k.cpp", "orchestration/o.cpp"):
                p = Path(output_dir) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("// stub")

        monkeypatch.setattr(tr, "_compile_case_program", _fake_compile)
        monkeypatch.setattr(tr, "_install_backend", lambda *_a: None)
        boom = lambda *_a: (_ for _ in ()).throw(AssertionError("materialized under --codegen-only"))  # noqa: E731
        cg_case = st.case(AbsProgram, inputs=boom, name="cg_skip", golden=boom)
        _compile_for_cache(cg_case, tmp_path, "a2a3", False, False, None, codegen_only=True)
        assert tr.TestRunner(RunConfig(codegen_only=True))._run_inline(cg_case, "a2a3sim").passed
        assert not (tmp_path / "golden.py").exists() and not (tmp_path / "data").exists()

    def test_named_inputs_and_fork_safe_contracts(self, tmp_path, monkeypatch):
        from harness.core import test_runner as tr  # noqa: PLC0415

        with pytest.raises(TypeError, match="dict keyed by parameter names"):
            st.case(orchestrator, inputs=[st.zeros((M, N), pl.FP32), st.zeros((M, N), pl.FP32)])
        with pytest.raises(TypeError, match="dict keyed by parameter names"):
            st.case(AbsProgram, inputs=lambda: (torch.zeros(M, N), torch.zeros(M, N))).tensor_specs
        with pytest.raises(ValueError, match="st.tensor"):
            JitKernel(
                orchestrator, inputs={"a": lambda: torch.zeros(M, N), "out": st.zeros((M, N), pl.FP32)}
            ).build_program()

        calls = 0

        def _joint():
            nonlocal calls
            calls += 1
            return torch.full((M, N), 2.0), torch.full((M, N), 5.0)

        joint_case = st.case(
            orchestrator,
            inputs={"a": st.zeros((M, N), pl.FP32), "out": st.zeros((M, N), pl.FP32), ("a", "out"): _joint},
            golden=lambda t: t["a"] + t["out"],
        )
        joint_case.get_program()
        assert calls == 0
        s_map = {s.name: s for s in joint_case.for_platform("a2a3").tensor_specs}
        first_out = s_map["out"].init_value()
        first_out.zero_()
        assert calls == 1 and torch.equal(
            joint_case.for_platform("a5").tensor_specs[1].init_value(), torch.full((M, N), 5.0)
        )

        @jit.incore
        def _mix_k(
            x: pl.Tensor[[M, N], pl.UINT32],
            y: pl.Tensor,
            out: pl.Out[pl.Tensor[[M, N], pl.UINT32]],
            flag: pl.constexpr,
        ):
            return pl.store(pl.load(x, [0, 0], [M, N]), [0, 0], out)

        @jit
        def _mix_orch(
            x: pl.Tensor[[M, N], pl.UINT32],
            y: pl.Tensor,
            out: pl.Out[pl.Tensor[[M, N], pl.UINT32]],
            flag: pl.constexpr = True,
        ):
            return _mix_k(x, y, out, flag)

        from pypto.ir.param_info import _extract_func_param_infos  # noqa: PLC0415

        mix_prog = JitKernel(
            _mix_orch,
            inputs={"x": st.ones((M, N), torch.int32), "y": torch.ones((M, N), dtype=torch.uint32)},
        ).build_program()
        assert [i.dtype for i in _extract_func_param_infos(mix_prog.get_function("_mix_orch"))[0]] == [
            pl.UINT32,
            pl.UINT32,
            pl.UINT32,
        ]

        @jit
        def _ann_orch(
            x: pl.Tensor[[M, N], pl.UINT32],
            out: pl.Out[pl.Tensor[[M, N], pl.UINT32]],
            flag: pl.constexpr = True,
        ):
            return _mix_k(x, x, out, flag)

        with pytest.raises(ValueError, match="pl.constexpr"):
            JitKernel(
                _mix_orch,
                inputs={
                    ("x", "flag"): lambda: (torch.ones((M, N), dtype=torch.int32), False),
                    "y": st.ones((M, N), pl.FP32),
                },
            )
        with pytest.raises(ValueError, match="pl.constexpr"):
            st.case(
                _ann_orch, inputs=lambda: {"x": torch.ones((M, N), dtype=torch.int32), "flag": False}
            ).tensor_specs

        rebound = Case(
            JitKernel(orchestrator, inputs={"a": st.zeros((M, N), pl.FP32)}),
            name="rebound",
            inputs={"a": st.ones((M, N), pl.FP32), "out": st.zeros((M, N), pl.FP32)},
        )
        assert rebound.kernel.inputs is rebound.inputs
        assert st.arange(0.0, 1e-13, 1.0, dtype=torch.float32).shape == (1,) and st.arange(
            0.0, 1.0, 0.1, dtype=torch.float32
        ).shape == (10,)

        def _stub_compile(_tc: Any, _p: Any, *, output_dir: str | Path, **_k: Any) -> None:
            for rel in ("kernels/k.cpp", "orchestration/o.cpp"):
                p = Path(output_dir) / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text("// stub")

        monkeypatch.setattr(tr, "_compile_case_program", _stub_compile)
        monkeypatch.setattr(tr, "_install_backend", lambda *_a: None)
        _compile_for_cache(joint_case, tmp_path / "fork", "a2a3", False, False, None, skip_golden=True)
        assert not (tmp_path / "fork" / "golden.py").exists()
        tr._ensure_base_golden(joint_case, tmp_path / "fork")
        assert (tmp_path / "fork" / "golden.py").is_file() and (
            tmp_path / "fork" / "data" / "out" / "out.pt"
        ).is_file()


class TestGoldenAdaptation:
    """The golden callable reaches the pipeline's in-place contract."""

    def _tensors(self) -> dict[str, torch.Tensor]:
        return {"a": torch.randn(M, N), "out": torch.zeros(M, N)}

    def test_returned_tensor_is_written_to_the_single_output(self):
        case_obj = _jit_case()
        tensors = self._tensors()
        case_obj.compute_expected(tensors)
        assert torch.equal(tensors["out"], torch.abs(tensors["a"]))

    def test_closure_over_test_locals_is_allowed(self):
        """The golden runs in this process, so it may capture anything."""
        scale = 3.0
        case_obj = _jit_case(name="abs_closure", golden=lambda t: torch.abs(t["a"]) * scale)
        tensors = self._tensors()
        case_obj.compute_expected(tensors)
        assert torch.equal(tensors["out"], torch.abs(tensors["a"]) * scale)

    def test_in_place_golden_is_left_alone(self):
        def golden(t):
            t["out"][:] = torch.abs(t["a"])

        tensors = self._tensors()
        _jit_case(name="abs_inplace", golden=golden).compute_expected(tensors)
        assert torch.equal(tensors["out"], torch.abs(tensors["a"]))

    def test_dict_return_must_name_the_outputs(self):
        tensors = self._tensors()
        _jit_case(name="abs_dict", golden=lambda t: {"out": torch.abs(t["a"])}).compute_expected(tensors)
        assert torch.equal(tensors["out"], torch.abs(tensors["a"]))

        with pytest.raises(ValueError, match="unknown output"):
            bad = _jit_case(name="abs_bad_key", golden=lambda t: {"wrong": t["a"]})
            bad.compute_expected(self._tensors())

    def test_wrong_return_type_is_reported(self):
        with pytest.raises(TypeError, match="expected a torch.Tensor"):
            _jit_case(name="abs_bad_type", golden=lambda t: "nope").compute_expected(self._tensors())

    def test_missing_golden_is_reported(self):
        with pytest.raises(ValueError, match="has no golden"):
            st.case(
                orchestrator,
                inputs={"a": st.randn((M, N), pl.FP32), "out": st.zeros((M, N), pl.FP32)},
                name="abs_no_golden",
            ).compute_expected(self._tensors())


class TestDeclaration:
    """``st.cases`` and the legacy adapter."""

    def test_duplicate_names_are_rejected(self):
        with pytest.raises(ValueError, match="duplicate case name"):
            st.cases(_jit_case(name="dup"), _jit_case(name="dup"))

    def test_empty_declaration_is_rejected(self):
        with pytest.raises(ValueError, match="at least one case"):
            st.cases()

    def test_from_legacy_preserves_the_case(self):
        """A wrapped ``PTOTestCase`` keeps its program, tensors and golden."""
        legacy = AbsLegacyCase()
        wrapped = from_legacy(legacy)
        assert wrapped.get_name() == legacy.get_name()
        assert wrapped.get_program() is AbsProgram
        assert [s.name for s in wrapped.tensor_specs] == [s.name for s in legacy.tensor_specs]

        tensors = {"a": torch.randn(M, N), "out": torch.zeros(M, N)}
        wrapped.compute_expected(tensors)
        assert torch.equal(tensors["out"], torch.abs(tensors["a"]))

    def test_from_legacy_preserves_a_run_config_memory_planner(self):
        """A planner carried only by the legacy ``RunConfig`` survives the wrap.

        ``_resolve_case_memory_planner`` reads ``get_memory_planner()`` first
        and the case's own ``RunConfig`` second. A ``Case`` rebuilds that
        ``RunConfig`` from the tolerances alone, so without folding the second
        channel into the first the wrapped case would silently fall through to
        the session planner.
        """
        legacy = AbsLegacyCase(RunConfig(memory_planner=MemoryPlanner.DSA_RP))
        assert legacy.get_memory_planner() is None, "the planner rides on the config only"
        assert from_legacy(legacy).get_memory_planner() == MemoryPlanner.DSA_RP

    def test_from_legacy_preserves_buffer_representation(self):
        legacy = AbsLegacyCase(enable_buffer_ir=True)
        assert from_legacy(legacy).get_enable_buffer_ir()

    def test_from_legacy_prefers_the_explicit_planner(self):
        """``get_memory_planner()`` still outranks the config's planner."""
        legacy = AbsLegacyCase(
            RunConfig(memory_planner=MemoryPlanner.DSA_RP), memory_planner=MemoryPlanner.PYPTO
        )
        assert from_legacy(legacy).get_memory_planner() == MemoryPlanner.PYPTO

    @pytest.mark.parametrize(
        ("bad_kw", "bad_val"),
        [
            ("tensors", []),
            ("scalars", []),
            ("platform", "a2a3"),
            ("dfx", DfxOptions(enable_dump_args=1)),
            ("memory_planner", MemoryPlanner.PYPTO),
            ("strategy", OptimizationStrategy.Default),
            ("enable_buffer_ir", False),
            ("enable_pypto_l0c_double_buffer", True),
            ("config", {"memory_planner": MemoryPlanner.PYPTO}),
            ("case_config", {"memory_planner": MemoryPlanner.PYPTO}),
        ],
    )
    def test_removed_top_level_kwargs_are_rejected(self, bad_kw: str, bad_val: Any):
        assert not hasattr(st, "config")
        assert not hasattr(st, "CaseConfig")
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            _jit_case(**{bad_kw: bad_val})
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            Case(
                kernel=JitKernel(
                    orchestrator,
                    inputs={"a": st.randn((M, N), pl.FP32), "out": st.zeros((M, N), pl.FP32)},
                ),
                name="abs_bad_case_kw",
                **{bad_kw: bad_val},
            )

    def test_bind_item_and_default_getters(self):
        default_case = _jit_case(name="abs_default_pure")
        assert default_case.get_platform() is None
        assert default_case.get_strategy() == OptimizationStrategy.Default
        assert default_case.get_memory_planner() is None
        assert default_case.get_enable_pypto_l0c_double_buffer() is None
        assert default_case.get_enable_buffer_ir() is True
        # Omitted memory_planner defers to session --memory-planner.
        assert _resolve_case_memory_planner(default_case, MemoryPlanner.PYPTO) == MemoryPlanner.PYPTO

        bound = default_case.bind_item(
            "a5",
            strategy=OptimizationStrategy.Default,
            memory_planner=MemoryPlanner.DSA_RP,
            enable_pypto_l0c_double_buffer=True,
            enable_buffer_ir=False,
        )
        assert bound is not default_case
        assert default_case.get_platform() is None
        assert default_case.get_memory_planner() is None
        assert default_case.get_enable_buffer_ir() is True
        assert bound.get_platform() == "a5"
        assert bound.get_strategy() == OptimizationStrategy.Default
        assert bound.get_memory_planner() == MemoryPlanner.DSA_RP
        assert bound.get_enable_pypto_l0c_double_buffer() is True
        assert bound.get_enable_buffer_ir() is False

        # Explicit memory_planner=None overrides session --memory-planner back to compiler default.
        explicit_default = default_case.bind_item("a2a3", memory_planner=None)
        assert explicit_default.get_memory_planner() is None
        assert _resolve_case_memory_planner(explicit_default, MemoryPlanner.PYPTO) is None

        with pytest.raises(ValueError, match="Unknown platform"):
            default_case.bind_item("a9")
        with pytest.raises(TypeError, match="OptimizationStrategy"):
            default_case.bind_item("a2a3", strategy="Default")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="MemoryPlanner"):
            default_case.bind_item("a2a3", memory_planner="pypto")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="bool"):
            default_case.bind_item("a2a3", enable_pypto_l0c_double_buffer=1)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="bool"):
            default_case.bind_item("a2a3", enable_buffer_ir=1)  # type: ignore[arg-type]

    def test_platform_binding_and_unknown_platform(self):
        floating = _jit_case(name="abs_floating")
        assert floating.get_platform() is None
        assert floating.platform is None
        with pytest.raises(AttributeError):
            floating.platform = "a5"  # type: ignore[misc]

        floating.bind_platform("a5")
        assert floating.get_platform() == "a5"
        assert floating.platform == "a5"
        floating.bind_platform("a2a3")
        assert floating.get_platform() == "a5", "first bound platform stays fixed"

        with pytest.raises(ValueError, match="Unknown platform"):
            _jit_case(name="abs_bad_bind").bind_platform("a9")
        with pytest.raises(ValueError, match="Unknown platform"):
            _jit_case(name="abs_bad_for").for_platform("a9")

    def test_for_platform_binds_each_variant_independently(self):
        """One declared case serves N platform variants without cross-talk.

        ``st.cases`` hands the *same* object to every variant of a
        multi-platform item, so binding in place would pin the first variant's
        platform for all of them.
        """
        declared = _jit_case(name="abs_matrix")
        variants = {p: declared.for_platform(p) for p in ("a2a3", "a2a3sim", "a5", "a5sim")}

        assert declared.get_platform() is None, "the declaration itself stays unbound"
        for platform, bound in variants.items():
            assert bound is not declared
            assert bound.get_platform() == platform
            assert bound.platform == platform
        assert len({id(v) for v in variants.values()}) == 4, "one case object per variant"

    def test_cache_id_separates_scalars_and_callables(self):
        """Distinct scalars, seeds, default-arg lambdas, and bound methods produce distinct cache IDs."""
        a, out = st.randn((M, N), pl.FP32, seed=0), st.zeros((M, N), pl.FP32)
        one = JitKernel(scaled_entry, inputs={"a": a, "out": out, "scale": 1.0})
        two = JitKernel(scaled_entry, inputs={"a": a, "out": out, "scale": 2.0})
        seeded = JitKernel(
            scaled_entry,
            inputs={"a": st.randn((M, N), pl.FP32, seed=1), "out": out, "scale": 1.0},
        )
        def_ids = {
            JitKernel(
                orchestrator,
                inputs={"a": st.tensor((M, N), pl.FP32, init=lambda v=v: torch.full((M, N), v)), "out": out},
            ).cache_id()
            for v in (1.0, 2.0)
        }
        kw_ids = {
            JitKernel(
                orchestrator,
                inputs={
                    "a": st.tensor((M, N), pl.FP32, init=lambda *, v=v: torch.full((M, N), v)),
                    "out": out,
                },
            ).cache_id()
            for v in (1.0, 2.0)
        }

        class _InputFactory:
            def __init__(self, fill: float):
                self.fill = fill

            def make(self) -> torch.Tensor:
                return torch.full((M, N), self.fill)

        method_ids = {
            JitKernel(
                orchestrator,
                inputs={"a": st.tensor((M, N), pl.FP32, init=_InputFactory(v).make), "out": out},
            ).cache_id()
            for v in (1.0, 2.0)
        }
        import torch as _local_torch  # noqa: PLC0415

        mod_ids = {
            st.tensor((M, N), pl.FP32, init=lambda v=v: _local_torch.full((M, N), v)).init_tag
            for v in (1.0, 2.0)
        }
        builtin_ids = {
            st.tensor((M, N), pl.FP32, init=functools.partial(math.sin, v)).init_tag for v in (1, 2)
        }
        assert len({one.cache_id(), two.cache_id(), seeded.cache_id()}) == 3
        assert len(def_ids) == 2 and len(kw_ids) == 2 and len(method_ids) == 2
        assert len(mod_ids) == 2 and len(builtin_ids) == 2

    def test_cache_id_separates_scalar_types(self):
        """``1`` and ``1.0`` specialize differently and must not collide."""
        a, out = st.randn((M, N), pl.FP32), st.zeros((M, N), pl.FP32)
        assert JitKernel(scaled_entry, inputs={"a": a, "out": out, "scale": 1}).cache_id() != (
            JitKernel(scaled_entry, inputs={"a": a, "out": out, "scale": 1.0}).cache_id()
        )

    def test_cache_id_is_order_independent_across_dict_keys(self):
        """Dict key insertion order does not alter ``cache_id()``."""
        a, out = st.randn((M, N), pl.FP32), st.zeros((M, N), pl.FP32)
        assert (
            JitKernel(scaled_entry, inputs={"a": a, "out": out, "scale": 2.0}).cache_id()
            == JitKernel(scaled_entry, inputs={"scale": 2.0, "out": out, "a": a}).cache_id()
        )

    def test_cache_id_bounds_long_multi_input_names_below_name_max(self, tmp_path):
        """Many-input kernels stay below filesystem NAME_MAX while distinguishing tail edits."""

        @pl.jit
        def many_inputs_entry(
            t0: pl.Tensor,
            t1: pl.Tensor,
            t2: pl.Tensor,
            t3: pl.Tensor,
            t4: pl.Tensor,
            t5: pl.Tensor,
            out: pl.Out[pl.Tensor],
        ):
            return out

        def make_inputs(last_seed: int) -> dict[str, Any]:
            return {
                f"t{i}": st.tensor((32, 64), pl.FP32, init=lambda s=i: torch.full((32, 64), float(s)))
                for i in range(5)
            } | {
                "t5": st.randint(-4, 5, (32, 64), pl.INT8, seed=last_seed),
                "out": st.zeros((32, 64), pl.FP32),
            }

        cid_a = JitKernel(many_inputs_entry, inputs=make_inputs(17)).cache_id()
        cid_b = JitKernel(many_inputs_entry, inputs=make_inputs(18)).cache_id()
        assert cid_a.startswith("many_inputs_entry__")
        assert len(cid_a.encode("utf-8")) <= 140
        assert cid_a != cid_b
        work_dir = tmp_path / f"{cid_a}@a5@default@buffer_ir@aggressive@l0cdb1"
        work_dir.mkdir()
        assert work_dir.is_dir()

        def long_factory() -> dict[str, Any]:
            return make_inputs(17)

        long_factory.__name__ = "build_" + ("very_long_callable_inputs_factory_" * 6)
        cid_callable = JitKernel(many_inputs_entry, inputs=long_factory).cache_id()
        assert cid_callable.startswith("many_inputs_entry__")
        assert len(cid_callable.encode("utf-8")) <= 140

    def test_for_platform_carries_the_declaration_over(self):
        """``for_platform`` preserves tolerances and existing ``_bound_*`` compile bindings."""
        declared = _jit_case(name="abs_carry", rtol=1e-3, atol=1e-2)
        seeded = declared.bind_item(
            "a2a3",
            memory_planner=MemoryPlanner.PTOAS,
            enable_pypto_l0c_double_buffer=True,
            enable_buffer_ir=False,
        )
        bound = seeded.for_platform("a5")
        assert bound.name == declared.name
        assert bound.kernel is declared.kernel
        assert bound.golden is declared.golden
        assert bound.tensor_specs == declared.tensor_specs
        assert bound.get_memory_planner() == MemoryPlanner.PTOAS
        assert bound.get_enable_pypto_l0c_double_buffer() is True
        assert bound.get_enable_buffer_ir() is False
        assert (bound.config.rtol, bound.config.atol) == (1e-3, 1e-2)
        assert declared.platform is None and seeded.platform == "a2a3" and bound.platform == "a5"

        legacy = from_legacy(AbsLegacyCase(RunConfig(memory_planner=MemoryPlanner.DSA_RP)))
        legacy_a5 = legacy.for_platform("a5")
        assert legacy_a5.get_platform() == "a5"
        assert legacy_a5.get_memory_planner() == MemoryPlanner.DSA_RP

    def test_from_legacy_rejects_dfx_and_ignores_internal_platform(self):
        # Legacy PTOTestCase using self._platform internally does not pin Case.platform;
        # platform filtering goes through @pytest.mark.platforms(...).
        legacy_with_internal_plat = AbsLegacyCase(platform="a5")
        wrapped = from_legacy(legacy_with_internal_plat)
        assert wrapped.get_platform() is None
        assert not hasattr(wrapped, "with_dfx")
        assert not hasattr(wrapped, "get_dfx_options")

        with pytest.raises(ValueError, match="@pytest.mark.dfx"):
            from_legacy(AbsLegacyCase(RunConfig(enable_chip_swimlane=3)))

        class _ExplicitDfxLegacy(AbsLegacyCase):
            def get_dfx_options(self) -> DfxOptions | None:
                return DfxOptions(enable_dump_args=2)

        with pytest.raises(ValueError, match="@pytest.mark.dfx"):
            from_legacy(_ExplicitDfxLegacy())

        class _DisabledDfxLegacy(AbsLegacyCase):
            def get_dfx_options(self) -> DfxOptions | None:
                return DfxOptions()

        assert from_legacy(_DisabledDfxLegacy()).get_platform() is None


class TestPlatformMatrixCollection:
    """Declared cases against single- and multi-platform CLI through the real hooks.

    Platform restrictions and DFX toggles live exclusively on pytest markers
    (class, function, or per-entry ``pytest.param(..., marks=...)``), never on
    :class:`Case` itself.
    """

    PLATFORMS = ("a2a3", "a2a3sim", "a5", "a5sim")

    @staticmethod
    def _conftest() -> Any:
        """Load ``tests/st/conftest.py`` as a module; it is not importable by name."""
        import importlib.util  # noqa: PLC0415

        path = Path(__file__).resolve().parents[1] / "conftest.py"
        spec = importlib.util.spec_from_file_location("_st_conftest_under_test", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    @classmethod
    def _items(cls, case_obj: Case, marks: "list[Any] | None" = None) -> "list[Any]":
        """One stub item per matrix variant, shaped like the pytest items."""
        item_marks = list(marks or ())

        class _CallSpec:
            def __init__(self, params: dict) -> None:
                self.params = params

        class _Item:
            module = None

            def __init__(self, params: dict, name: str) -> None:
                self.callspec = _CallSpec(params)
                self.name = name
                self.nodeid = f"test_mod.py::{name}"

            def iter_markers(self, name: str | None = None) -> Any:
                return iter([m for m in item_marks if name is None or m.name == name])

            def get_closest_marker(self, name: str) -> Any:
                return next((m for m in item_marks if m.name == name), None)

        return [_Item({"_st_case": case_obj, "_st_platform": p}, f"test_it[{p}]") for p in cls.PLATFORMS]

    @staticmethod
    def _config(platform_opt: str) -> Any:
        class _Hook:
            def __init__(self) -> None:
                self.deselected: list[Any] = []

            def pytest_deselected(self, items: "list[Any]") -> None:
                self.deselected.extend(items)

        class _Config:
            def __init__(self) -> None:
                self.hook = _Hook()

            def getoption(self, name: str) -> Any:
                if name == "--platform":
                    return platform_opt
                return None

        return _Config()

    @classmethod
    def _unexpanded_item(cls, case_obj: Case, marks: "list[Any] | None" = None) -> "list[Any]":
        """The single-platform shape: no matrix, so no platform param at all."""
        items = cls._items(case_obj, marks=marks)[:1]
        del items[0].callspec.params["_st_platform"]
        items[0].name = f"test_it[{case_obj.name}]"
        items[0].nodeid = f"test_mod.py::test_it[{case_obj.name}]"
        return items

    def test_per_entry_platforms_mark_filters_multi_platform_matrix(self):
        """Per-entry ``pytest.param(..., marks=pytest.mark.platforms('a5'))`` keeps only ``a5``."""
        conf = self._conftest()
        a5_mark = pytest.mark.platforms("a5", reason="per-entry a5 restriction").mark
        onboard_mark = pytest.mark.platforms("a2a3", "a5", reason="onboard suite").mark
        free = _jit_case(name="abs_free_entry")
        a5_only = _jit_case(name="abs_a5_entry")

        # Multi-platform run (--platform=a2a3,a5) with class onboard mark + per-entry a5 mark
        items = [
            it
            for it in (
                self._items(free, marks=[onboard_mark]) + self._items(a5_only, marks=[a5_mark, onboard_mark])
            )
            if it.callspec.params["_st_platform"] in {"a2a3", "a5"}
        ]
        for it in items:
            c = it.callspec.params["_st_case"]
            p = it.callspec.params["_st_platform"]
            it.name = f"test_it[{c.name}-{p}]"

        config = self._config("a2a3,a5")
        kept = list(items)
        conf.pytest_collection_modifyitems(config, kept)

        assert [i.name for i in kept] == [
            "test_it[abs_free_entry-a2a3]",
            "test_it[abs_free_entry-a5]",
            "test_it[abs_a5_entry-a5]",
        ]
        assert [i.name for i in config.hook.deselected] == ["test_it[abs_a5_entry-a2a3]"]

        seen: dict[str, Any] = {}
        for item in kept:
            conf._collect_test_case_from_item(item, seen, None, "a2a3")
        assert sorted(seen) == [
            "abs_a5_entry@a5@default@buffer_ir",
            "abs_free_entry@a2a3@default@buffer_ir",
            "abs_free_entry@a5@default@buffer_ir",
        ]

    def test_per_entry_platforms_mark_filters_single_platform_runs(self):
        """Single-platform runs (``--platform=a2a3`` vs ``--platform=a5``) deselect/keep per-entry marks."""
        conf = self._conftest()
        a5_mark = pytest.mark.platforms("a5", reason="per-entry a5 restriction").mark
        free = _jit_case(name="abs_single_free")
        a5_only = _jit_case(name="abs_single_a5")

        # --platform=a2a3: free survives, a5_only is deselected
        items_a2a3 = self._unexpanded_item(free) + self._unexpanded_item(a5_only, marks=[a5_mark])
        cfg_a2a3 = self._config("a2a3")
        conf.pytest_collection_modifyitems(cfg_a2a3, items_a2a3)
        assert [i.name for i in items_a2a3] == ["test_it[abs_single_free]"]
        assert [i.name for i in cfg_a2a3.hook.deselected] == ["test_it[abs_single_a5]"]

        # --platform=a5: both survive and resolve platform "a5"
        items_a5 = self._unexpanded_item(free) + self._unexpanded_item(a5_only, marks=[a5_mark])
        cfg_a5 = self._config("a5")
        conf.pytest_collection_modifyitems(cfg_a5, items_a5)
        assert [i.name for i in items_a5] == ["test_it[abs_single_free]", "test_it[abs_single_a5]"]
        assert cfg_a5.hook.deselected == []
        for it in items_a5:
            assert conf._resolve_item_platform(it, cfg_a5) == "a5"

    def test_per_entry_dfx_and_compile_marks_overlay_onto_test_config(self):
        """``@pytest.mark.compile`` and ``@pytest.mark.dfx`` feed ``test_config`` and Stage 1 keys."""
        conf = self._conftest()
        dfx_mark = pytest.mark.dfx(dump_args=2).mark
        compile_mark = pytest.mark.compile(
            memory_planner=MemoryPlanner.PTOAS,
            strategy="Default",
            enable_buffer_ir=False,
            enable_pypto_l0c_double_buffer=True,
        ).mark
        shared_case = _jit_case(name="abs_shared_entry", rtol=1e-3, atol=1e-2)
        plain_item = self._unexpanded_item(shared_case)[0]
        override_item = self._unexpanded_item(
            shared_case,
            marks=[compile_mark, dfx_mark, pytest.mark.platforms("a5", reason="a5 entry").mark],
        )[0]

        # Reusing one shared Case across unmarked and @pytest.mark.compile items yields distinct Stage 1 keys.
        seen: dict[str, Any] = {}
        conf._collect_test_case_from_item(plain_item, seen, None, "a2a3")
        conf._collect_test_case_from_item(override_item, seen, None, "a5")
        assert sorted(seen) == [
            "abs_shared_entry@a2a3@default@buffer_ir",
            "abs_shared_entry@a5@ptoas@l0cdb1",
        ]
        assert shared_case.get_platform() is None
        assert shared_case.get_memory_planner() is None
        assert shared_case.get_enable_buffer_ir() is True

        cfg_a2a3 = self._config("a2a3")
        cfg_a5 = self._config("a5")
        baseline = RunConfig()
        prior_ctx = _passes.PassContext.current()
        plain_gen = conf.test_config.__wrapped__(
            SimpleNamespace(node=plain_item, config=cfg_a2a3),
            baseline,
        )
        plain_resolved = next(plain_gen)
        assert _passes.PassContext.current() is prior_ctx
        with contextlib.suppress(StopIteration):
            next(plain_gen)
        assert plain_resolved.platform == "a2a3"
        assert plain_resolved.enable_dump_args == 0
        assert plain_resolved.save_kernels is False
        assert plain_resolved.memory_planner is None
        assert (plain_resolved.rtol, plain_resolved.atol) == (1e-3, 1e-2)

        override_gen = conf.test_config.__wrapped__(
            SimpleNamespace(node=override_item, config=cfg_a5),
            baseline,
        )
        override_resolved = next(override_gen)
        active_ctx = _passes.PassContext.current()
        assert active_ctx is not None
        assert active_ctx is not prior_ctx
        assert active_ctx.get_enable_buffer_ir() is False
        assert active_ctx.get_enable_pypto_l0c_double_buffer() is True
        assert active_ctx.get_memory_planner() == MemoryPlanner.PTOAS
        with contextlib.suppress(StopIteration):
            next(override_gen)
        assert _passes.PassContext.current() is prior_ctx
        assert override_resolved.platform == "a5"
        assert override_resolved.enable_dump_args == 2
        assert override_resolved.save_kernels is True
        assert override_resolved.memory_planner == MemoryPlanner.PTOAS
        assert override_resolved.strategy == OptimizationStrategy.Default
        assert (override_resolved.rtol, override_resolved.atol) == (1e-3, 1e-2)

    def test_an_unpinned_case_still_spans_the_matrix(self):
        """An unmarked case keeps every variant in the active matrix."""
        conf = self._conftest()
        declared = _jit_case(name="abs_free_key")

        seen: dict[str, Any] = {}
        items = self._items(declared)
        for item in items:
            conf._collect_test_case_from_item(item, seen, None, "a2a3")

        assert sorted(seen) == [f"abs_free_key@{p}@default@buffer_ir" for p in sorted(self.PLATFORMS)]
        assert len({id(c) for c in seen.values()}) == 4
        assert declared.get_platform() is None, "the declaration itself stays unbound"

        kept = list(items)
        conf.pytest_collection_modifyitems(self._config(",".join(self.PLATFORMS)), kept)
        assert len(kept) == 4, "an unmarked case keeps every variant"


class TestCustomCompare:
    """``compare=`` replaces the elementwise check the harness performs."""

    def test_non_callable_is_rejected(self):
        with pytest.raises(TypeError, match="compare must be callable"):
            _jit_case(name="abs_bad_compare", compare="nope")

    def test_only_a_case_carries_a_comparator(self):
        """Matched by type, so nothing else can look like it carries one.

        ``PTOTestCase`` has no such attribute, and a ``Mock`` answers truthily
        to *any* attribute — an attribute check would send it down the
        persist-then-compare path with no artifacts to read, which is how this
        was found.
        """
        assert _case_comparator(AbsLegacyCase()) is None
        assert _case_comparator(Mock()) is None, "a Mock must not look like it has a comparator"
        assert _case_comparator(_jit_case(name="abs_no_compare")) is None
        assert _case_comparator(_jit_case(name="abs_has_compare", compare=lambda a, e: None)) is not None

    @pytest.mark.skipif(not _ptoas_available(), reason="ptoas is required to generate kernel sources")
    def test_comparator_sees_the_persisted_outputs(self):
        """It receives ``data/actual`` and ``data/out``, keyed by output name.

        Compiled for real so the golden and ``golden.py``'s ``__outputs__`` are
        the genuine artefacts; only the device run is stood in for, by writing
        the actuals the run would have persisted.
        """
        case_obj = _jit_case()
        work_dir = Path(tempfile.mkdtemp(prefix="case_compare_"))
        try:
            _compile_for_cache(case_obj, work_dir, "a2a3", False, False, None)
            expected = torch.load(work_dir / "data" / "out" / "out.pt")

            # Stand in for the device run: persist an output that is close but
            # not elementwise-equal, so a comparator that looks at the whole
            # tensor can accept what the default check would reject.
            actual = expected + 1e-2
            (work_dir / "data" / "actual").mkdir(parents=True, exist_ok=True)
            torch.save(actual, work_dir / "data" / "actual" / "out.pt")

            seen: dict[str, Any] = {}

            def record(actual_map, expected_map):
                seen["names"] = sorted(actual_map)
                seen["match"] = torch.equal(actual_map["out"], actual) and torch.equal(
                    expected_map["out"], expected
                )

            _compare_persisted_outputs(work_dir, record)
            assert seen["names"] == ["out"], "keyed by the output names golden.py declares"
            assert seen["match"], "the comparator receives the persisted tensors verbatim"

            # The default check rejects this pair; a whole-tensor comparator accepts it.
            with pytest.raises(AssertionError):
                validate_persisted_outputs(work_dir, rtol=1e-5, atol=1e-5)

            def rel_err_under(limit):
                def compare(actual_map, expected_map):
                    for name, got in actual_map.items():
                        ref = expected_map[name].float()
                        rel = (got.float() - ref).norm() / ref.norm()
                        assert rel < limit, f"{name}: rel_err {rel:.3e} exceeds {limit}"

                return compare

            _compare_persisted_outputs(work_dir, rel_err_under(2e-2))
            with pytest.raises(AssertionError, match="rel_err"):
                _compare_persisted_outputs(work_dir, rel_err_under(1e-9))
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)

    def test_missing_persisted_outputs_are_reported(self):
        empty = Path(tempfile.mkdtemp(prefix="case_compare_empty_"))
        try:
            with pytest.raises((AssertionError, FileNotFoundError)):
                _compare_persisted_outputs(empty, lambda a, e: None)
        finally:
            shutil.rmtree(empty, ignore_errors=True)


class _TwoNameCase(AbsLegacyCase):
    """A legacy case whose name is an argument, so one body can build two."""

    __test__ = False

    def __init__(self, name: str) -> None:
        super().__init__()
        self._name = name

    def get_name(self) -> str:
        return self._name


def _body_that_runs_two_distinct_cases(test_runner):
    """Stand-in for a test body that runs more than one case."""
    test_runner.run(_TwoNameCase("first_of_two"))
    test_runner.run(_TwoNameCase("second_of_two"))


def _body_that_skips_on_a_missing_optional_dep():
    """Stand-in for a unit-test body guarding an optional dependency.

    ``pytest.importorskip`` raises ``Skipped``, which derives from
    ``BaseException`` — the exact shape that used to escape discovery.
    """
    msgpack = pytest.importorskip("_pypto_no_such_optional_module")
    return msgpack


class TestCollectionIsNeverAbortedByADiscoveredCall:
    """Discovery runs code out of test bodies; it must never take the session down.

    ``_eval_arg_node`` resolves a constructor argument by *invoking* the callee,
    so a body containing ``pytest.importorskip("...")`` for an absent module
    raised ``Skipped`` inside ``pytest_collection_finish``. ``Skipped`` is a
    ``BaseException``, so both call sites' ``except Exception`` guards missed it,
    and a skip escaping a collection hook is not a skip — under xdist it is a
    session-wide INTERNALERROR that reports zero tests.
    """

    @staticmethod
    def _conftest() -> Any:
        return TestPlatformMatrixCollection._conftest()

    @staticmethod
    def _item(func: Any) -> Any:
        """A stub item shaped like the attributes discovery actually reads."""

        class _Item:
            module = sys.modules[__name__]
            callspec = None

            def __init__(self) -> None:
                self.function = func
                self.path = Path(__file__)

            def iter_markers(self, name: str | None = None) -> Any:
                return iter(())

        return _Item()

    def test_a_call_that_raises_skipped_is_merely_unresolvable(self):
        """The BaseException is converted at the one place discovery invokes code."""
        conf = self._conftest()
        node = ast.parse('pytest.importorskip("_pypto_no_such_optional_module")').body[0].value

        with pytest.raises(conf._Unresolvable):
            conf._eval_arg_node(node, {}, {}, {"pytest": pytest})

    def test_such_a_body_leaves_collection_intact(self):
        """End to end: the body is walked, nothing is discovered, nothing raises."""
        conf = self._conftest()
        seen: dict[str, Any] = {}

        item = self._item(_body_that_skips_on_a_missing_optional_dep)
        conf._collect_test_case_from_item(item, seen, None, "a2a3")

        assert seen == {}, "no PTOTestCase in that body — and no crash reaching that conclusion"

    def test_every_constructor_in_a_body_is_filed(self):
        """Not just the first. A body running two cases needs a future for both.

        Returning after the first left the second to the serial inline path
        *and* reported ``True``, so the undiscovered inventory never named it --
        the miss was invisible to the very guard meant to catch it.
        """
        conf = self._conftest()
        seen: dict[str, Any] = {}

        found = conf._collect_test_case_from_item(
            self._item(_body_that_runs_two_distinct_cases), seen, None, "a2a3"
        )

        assert found is True
        assert sorted(c.get_name() for c in seen.values()) == ["first_of_two", "second_of_two"]

    def test_only_items_under_tests_st_are_walked(self):
        """A session hook fires for every item; only ST bodies are ours to parse."""
        conf = self._conftest()
        tests_dir = Path(__file__).resolve().parents[2]

        class _PathItem:
            def __init__(self, path: Path) -> None:
                self.path = path

        ut_case = tests_dir / "ut" / "ir" / "expressions" / "test_call_arg_directions.py"
        assert conf._is_st_item(_PathItem(Path(__file__)))
        assert not conf._is_st_item(_PathItem(ut_case))


class TestInlineCaseGuard:
    """Collection fails when a test reaches the runner with no declared case.

    tests/st is at zero inline-compiled cases. Keeping it there needs a hard
    failure rather than a summary line: the advisory-only version of this report
    sat unread while the count reached 76.
    """

    @staticmethod
    def _conftest() -> Any:
        return TestPlatformMatrixCollection._conftest()

    @staticmethod
    def _item(node_id: str, markers: "list[Any]", swimlane_level: int = 0) -> Any:
        opts = {
            "--chip-swimlane-level": swimlane_level,
            "--enable-chip-swimlane": swimlane_level,
            "--codegen-only": False,
            "--device": "0",
        }

        class _Item:
            nodeid = node_id
            name = node_id.rsplit("::", 1)[-1]
            module = None
            fixturenames = ("test_runner",)
            config = SimpleNamespace(getoption=lambda n, default=None: opts.get(n, default))

            def iter_markers(self, name: str | None = None) -> Any:
                return iter([m for m in markers if name is None or m.name == name])

            def get_closest_marker(self, name: str) -> Any:
                return next((m for m in markers if m.name == name), None)

        return _Item()

    @staticmethod
    def _marker(name: str, *args: Any, **kwargs: Any) -> Any:
        class _Marker:
            pass

        m = _Marker()
        m.name, m.args, m.kwargs = name, args, kwargs
        return m

    @pytest.mark.parametrize(
        ("markers", "skipped"),
        [
            ([], False),
            ([pytest.mark.skip(reason="unconditional")], True),
            ([pytest.mark.skipif(False, reason="feature present")], False),
            ([pytest.mark.skipif(True, reason="feature missing")], True),
            ([pytest.mark.skipif(condition="sys.version_info.major < 3", reason="requires Python 3")], False),
            ([pytest.mark.skipif(False, reason="first"), pytest.mark.skipif(True, reason="second")], True),
        ],
    )
    def test_discovery_honors_pytest_skip_conditions(self, request, markers, skipped):
        # Attach after setup so the skipped cases also exercise discovery.
        for marker in markers:
            request.node.add_marker(marker)
        assert self._conftest()._will_not_run(request.node) is skipped

    def test_strict_case_discovery_rejects_undiscovered_st_items(self, tmp_path):
        conf = self._conftest()
        item = self._item("tests/st/test_undiscovered.py::test_inline", [])
        item.path = Path(__file__)
        session = SimpleNamespace(
            items=[item],
            config=SimpleNamespace(
                rootpath=tmp_path,
                option=SimpleNamespace(collectonly=False),
                getoption=lambda n, default=None: True if n == "--strict-case-discovery" else default,
            ),
        )
        with pytest.raises(pytest.UsageError, match="reach test_runner with no case collection could read"):
            conf._discover_cases(session, {}, None, "a2a3")

    def test_dfx_marker_validation_and_precedence(self):
        conf = self._conftest()
        # Registered markers must include canonical markers and omit retired legacy markers.
        lines: list[str] = []
        reg_cfg = SimpleNamespace(
            addinivalue_line=lambda _k, val: lines.append(val),
            pluginmanager=SimpleNamespace(hasplugin=lambda _n: True, register=lambda *_a, **_k: None),
            getoption=lambda _n: None,
        )
        conf.pytest_configure(reg_cfg)
        registered = {line.split(":", 1)[0].split("(", 1)[0].strip() for line in lines}
        assert {"compile", "dfx", "isolated_process", "ci_unscheduled"} <= registered
        assert not ({"swimlane", "extra_swimlane", "without_swimlane", "inline_case", "slow"} & registered)

        invalid_compile_markers = [
            self._marker("compile"),
            self._marker("compile", "ptoas"),
            self._marker("compile", unknown=True),
            self._marker("compile", memory_planner="bogus"),
            self._marker("compile", memory_planner=123),
            self._marker("compile", enable_buffer_ir=1),
            self._marker("compile", enable_buffer_ir=None),
            self._marker("compile", strategy="Fastest"),
            self._marker("compile", strategy=123),
            self._marker("compile", enable_pypto_l0c_double_buffer=1),
        ]
        for bad_c in invalid_compile_markers:
            with pytest.raises(pytest.UsageError):
                conf._validate_st_item_markers(self._item("t.py::test_bad_compile", [bad_c]))

        # Falsiness/reset values (enable_buffer_ir=False, memory_planner=None / "default") are valid!
        for valid_c in (
            self._marker("compile", enable_buffer_ir=False),
            self._marker("compile", memory_planner=None),
            self._marker("compile", memory_planner="default"),
            self._marker("compile", memory_planner="dsa-rp", enable_pypto_l0c_double_buffer=False),
        ):
            conf._validate_st_item_markers(self._item("t.py::test_ok_compile", [valid_c]))

        # Outer-to-inner precedence: pytest.param mark > function mark > class mark > CLI.
        class_m = self._marker("compile", memory_planner="pypto", enable_buffer_ir=False)
        func_m = self._marker("compile", memory_planner="dsa-rp")
        param_m = self._marker("compile", memory_planner="default", enable_pypto_l0c_double_buffer=True)
        layered = self._item("t.py::test_layered", [func_m, param_m, class_m])
        layered.callspec = SimpleNamespace(params={}, marks=[param_m])
        resolved_c = conf._resolve_item_compile(
            layered,
            SimpleNamespace(getoption=lambda n, d=None: "ptoas" if n == "--memory-planner" else d),
        )
        assert resolved_c.memory_planner is None
        assert resolved_c.enable_buffer_ir is False
        assert resolved_c.enable_pypto_l0c_double_buffer is True
        assert resolved_c.explicit_keys == frozenset(
            {"memory_planner", "enable_buffer_ir", "enable_pypto_l0c_double_buffer"}
        )

        invalid_markers = [
            self._marker("dfx"),
            self._marker("dfx", "swimlane"),
            self._marker("dfx", unknown=True),
            self._marker("dfx", swimlane=False, dump_args=0),
            self._marker("dfx", swimlane=-1),
            self._marker("dfx", swimlane=5),
            self._marker("dfx", swimlane="4"),
            self._marker("dfx", dump_args="bogus"),
            self._marker("dfx", dump_args=99),
            self._marker("dfx", pmu=-1),
            self._marker("dfx", pmu="2"),
            self._marker("dfx", dep_gen=1),
            self._marker("dfx", scope_stats="yes"),
        ]
        for bad in invalid_markers:
            with pytest.raises(pytest.UsageError):
                conf._validate_st_item_markers(self._item("t.py::test_bad", [bad]))

        # Bare boolean True preserves an explicit non-zero CLI level; explicit marker level overrides CLI.
        cli_cfg = SimpleNamespace(
            getoption=lambda n: {
                "--chip-swimlane-level": 2,
                "--enable-chip-swimlane": 0,
                "enable_l2_swimlane_deprecated": False,
                "--dump-args": 3,
                "--enable-pmu": 4,
                "--enable-dep-gen": False,
                "--enable-scope-stats": False,
            }[n]
        )
        bool_item = self._item(
            "t.py::test_bool",
            [self._marker("dfx", swimlane=True, dump_args=True, pmu=True, dep_gen=True, scope_stats=True)],
        )
        assert conf._resolve_item_dfx(bool_item, cli_cfg) == DfxOptions(
            enable_chip_swimlane=2,
            enable_dump_args=3,
            enable_pmu=4,
            enable_dep_gen=True,
            enable_scope_stats=True,
        )

        explicit_item = self._item(
            "t.py::test_explicit",
            [self._marker("dfx", swimlane=3, dump_args=1, pmu=1)],
        )
        assert conf._resolve_item_dfx(explicit_item, cli_cfg) == DfxOptions(
            enable_chip_swimlane=3,
            enable_dump_args=1,
            enable_pmu=1,
        )

    def test_dfx_codegen_only_skip_contract(self):
        conf = self._conftest()
        dfx_sw = self._marker("dfx", swimlane=True)
        normal = self._item("t.py::test_dfx", [dfx_sw])
        assert conf.marker_skip_reason(normal) is None

        codegen = self._item("t.py::test_dfx_cg", [dfx_sw])
        codegen.config = SimpleNamespace(
            getoption=lambda n, default=None: True if n == "--codegen-only" else 0
        )
        assert (
            conf.marker_skip_reason(codegen)
            == "--codegen-only skips device execution, so no DFX record is written"
        )

    def test_isolated_process_and_ci_unscheduled_contracts(self, monkeypatch):
        conf = self._conftest()

        for bad_iso in (
            self._marker("isolated_process"),
            self._marker("isolated_process", reason="   "),
            self._marker("isolated_process", "a", reason="b"),
            self._marker("isolated_process", reason="ok", extra=1),
        ):
            with pytest.raises(pytest.UsageError):
                conf._validate_st_item_markers(self._item("t.py::test_iso", [bad_iso]))

        conf._validate_st_item_markers(
            self._item("t.py::test_iso_ok", [self._marker("isolated_process", reason="multi-runtime")])
        )

        for bad_ci in (
            self._marker("ci_unscheduled"),
            self._marker("ci_unscheduled", tier="weekly", reason="bad tier"),
            self._marker("ci_unscheduled", tier="daily"),
            self._marker("ci_unscheduled", tier="quarantine", reason="flaky"),
            self._marker("ci_unscheduled", tier="daily", reason="ok", platforms=[]),
            self._marker("ci_unscheduled", tier="daily", reason="ok", platforms=["gpu"]),
            self._marker("ci_unscheduled", tier="daily", reason="ok", platforms=["host"]),
        ):
            with pytest.raises(pytest.UsageError):
                conf._validate_st_item_markers(self._item("t.py::test_ci", [bad_ci]))

        daily_item = self._item(
            "t.py::test_daily",
            [self._marker("ci_unscheduled", tier="daily", platforms=["a2a3", "codegen"], reason="long")],
        )
        codegen_daily = self._item(
            "t.py::test_daily_codegen",
            [self._marker("ci_unscheduled", tier="daily", platforms=["codegen"], reason="cg daily")],
        )
        codegen_daily.config = SimpleNamespace(
            getoption=lambda n, default=None: True if n == "--codegen-only" else default
        )
        manual_item = self._item(
            "t.py::test_manual",
            [self._marker("ci_unscheduled", tier="manual", reason="profiling witness")],
        )
        a5_only_manual = self._item(
            "t.py::test_manual_a5",
            [self._marker("ci_unscheduled", tier="manual", platforms=["a5"], reason="a5 witness")],
        )
        quarantine_item = self._item(
            "t.py::test_quar",
            [self._marker("ci_unscheduled", tier="quarantine", reason="flaky", issue="#3782")],
        )
        a5_only_daily = self._item(
            "t.py::test_daily_a5",
            [self._marker("ci_unscheduled", tier="daily", platforms=["a5"], reason="a5 daily")],
        )

        monkeypatch.delenv("PYPTO_CI_TIER", raising=False)
        assert conf.marker_skip_reason(daily_item) is None
        assert conf.marker_skip_reason(quarantine_item) is None
        assert (
            conf.marker_skip_reason(manual_item)
            == "ci_unscheduled (manual): profiling witness (set PYPTO_CI_TIER=manual to run)"
        )
        assert conf.marker_skip_reason(a5_only_manual) is None

        monkeypatch.setenv("PYPTO_CI_TIER", "pr")
        assert conf.marker_skip_reason(daily_item) == "ci_unscheduled (daily): long"
        assert conf.marker_skip_reason(codegen_daily) == "ci_unscheduled (daily): cg daily"
        assert (
            conf.marker_skip_reason(manual_item)
            == "ci_unscheduled (manual): profiling witness (set PYPTO_CI_TIER=manual to run)"
        )
        assert conf.marker_skip_reason(quarantine_item) == "ci_unscheduled (quarantine): flaky"
        assert conf.marker_skip_reason(a5_only_daily) is None

        monkeypatch.setenv("PYPTO_CI_TIER", "daily")
        assert conf.marker_skip_reason(daily_item) is None
        assert (
            conf.marker_skip_reason(manual_item)
            == "ci_unscheduled (manual): profiling witness (set PYPTO_CI_TIER=manual to run)"
        )
        assert conf.marker_skip_reason(quarantine_item) == "ci_unscheduled (quarantine): flaky"

        monkeypatch.setenv("PYPTO_CI_TIER", "manual")
        assert conf.marker_skip_reason(daily_item) is None
        assert conf.marker_skip_reason(manual_item) is None
        assert conf.marker_skip_reason(quarantine_item) == "ci_unscheduled (quarantine): flaky"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
