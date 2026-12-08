# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Pass manager for IR transformations."""

import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum, unique
from pathlib import Path

from pypto.compile_profiling import CompileProfiler
from pypto.pypto_core import backend as _backend_core
from pypto.pypto_core import ir as core_ir
from pypto.pypto_core import passes

from .printer import python_print

# Regex to extract variable name from warning messages like:
#   "Unused variable 'foo' in function 'bar'"
_VAR_NAME_RE = re.compile(r"variable '([^']+)'")


def _format_warnings(
    ir_content: str,
    dump_filename: str,
    warnings: list[passes.Diagnostic],
) -> str:
    """Format warnings with gcc/clang-style source context from the printed IR.

    For each warning, locates the variable's definition line in the printed IR
    and emits a diagnostic pointing at it (file:line:col + source + caret).
    """
    lines = ir_content.splitlines()
    out: list[str] = []

    for d in warnings:
        m = _VAR_NAME_RE.search(d.message)
        if not m:
            # Fallback: no variable name extracted
            out.append(f"{dump_filename}: warning: {d.message} [{d.rule_name}]")
            continue

        var_name = m.group(1)
        # Find the first line where this variable is defined.
        # Patterns: `var:` (annotation), `var =` (assignment), or `var,` / `var ` in
        # multi-assignment like `a, b, c = pl.yield_(...)`.
        found = False
        for lineno_0, line in enumerate(lines):
            idx = line.find(var_name)
            if idx == -1:
                continue
            after = line[idx + len(var_name) :]
            # Must be followed by `:`, ` =`, `,`, or end-of-content (stripped)
            if not (
                after.startswith(":")
                or after.startswith(" =")
                or after.startswith(",")
                or after.lstrip() == ""
            ):
                continue
            # Verify it's not a substring of a longer identifier
            if idx > 0 and (line[idx - 1].isalnum() or line[idx - 1] == "_"):
                continue

            lineno = lineno_0 + 1  # 1-based
            col = idx + 1  # 1-based
            gutter_w = len(str(lineno))
            out.append(f"{dump_filename}:{lineno}:{col}: warning: {d.message} [{d.rule_name}]")
            out.append(f" {lineno:>{gutter_w}} | {line.rstrip()}")
            out.append(f" {' ' * gutter_w} | {' ' * idx}^{'~' * (len(var_name) - 1)}")
            found = True
            break

        if not found:
            out.append(f"{dump_filename}: warning: {d.message} [{d.rule_name}]")

    return "\n".join(out) + "\n" if out else ""


def _write_ir_dump(program: core_ir.Program, path: str, prefix: str, explicit_layout: bool) -> str:
    """Keep readable dumps and lossless Buffer companions together."""
    content = python_print(program, prefix=prefix, explicit_layout=explicit_layout)
    Path(path).write_text(content if content.endswith("\n") else content + "\n")
    binary_path = Path(path).with_suffix(".msgpack")
    if any(function.ir_stage == core_ir.FunctionIRStage.Buffer for function in program.functions.values()):
        # Buffer Python text is diagnostic, not executable DSL. Reuse the same
        # binary boundary as the roundtrip instrument for numerical replay.
        binary_path.write_bytes(core_ir.serialize(program))
    else:
        binary_path.unlink(missing_ok=True)
    return content


PassFactory = Callable[[], passes.Pass]


@dataclass(frozen=True)
class InputLayoutPolicy:
    """Loader capabilities for logical ND entry inputs and the packing cost horizon.

    An input named in nz_inputs may also be supplied in NZ. Reusable tensors
    can amortize one pack across expected_uses invocations. With steady_state,
    the objective scores one forward and excludes packing for inputs named in
    both tuples. Keep expected_uses at its default for steady_state.
    """

    nz_inputs: tuple[str, ...]
    reusable_tensors: tuple[str, ...] = ()
    expected_uses: int = 1
    steady_state: bool = False

    def __post_init__(self) -> None:
        if type(self.expected_uses) is not int or self.expected_uses < 1:
            raise ValueError("expected_uses must be a positive integer")
        if type(self.steady_state) is not bool:
            raise ValueError("steady_state must be a bool")
        if self.steady_state and self.expected_uses != 1:
            raise ValueError("steady_state requires expected_uses=1")
        for names in (self.nz_inputs, self.reusable_tensors):
            if type(names) is not tuple or any(type(n) is not str or not n for n in names):
                raise ValueError("Input layout names must be a tuple of nonempty parameter names")


@unique
class OptimizationStrategy(Enum):
    """Enumeration of optimization strategies."""

    Default = "Default"  # Full tensor-oriented PTO pipeline
    AutoLayout = "AutoLayout"  # Default pipeline with native layout selection
    AutoLayoutIntermediates = "AutoLayoutIntermediates"  # Select layouts before logical NZ is blocked


class PassDumpLevel(Enum):
    """Verbosity level for per-pass IR dumps (the ``dump_passes`` knob).

    Ordered from least to most detail. ``dump_passes`` accepts either this enum
    or a ``bool`` for backwards compatibility (``True`` -> ``CONCISE``,
    ``False`` -> ``NONE``); see :func:`coerce_dump_level`.

    Note: this is a plain ``Enum``, so every member is truthy —
    ``bool(PassDumpLevel.NONE) is True``. Never gate on a raw ``if dump_passes:``;
    route through :func:`coerce_dump_level` and compare ``is PassDumpLevel.NONE``.
    """

    NONE = 0  # No per-pass dumps.
    CONCISE = 1  # Concise canonical IR — the default; best for diffing passes.
    # Fully-resolved dump (issue #2088): every tile prints its effective
    # blayout/slayout/fractal (including tiles whose canonical view is implicit),
    # and distributed tensors surface their window-buffer back-reference, so a
    # layout/aliasing bug is decidable from the printed IR alone.
    EXPLICIT = 2


def coerce_dump_level(dump_passes: bool | PassDumpLevel) -> PassDumpLevel:
    """Normalize a ``dump_passes`` value (bool or enum) to a :class:`PassDumpLevel`.

    ``True`` maps to ``CONCISE`` (the historical dump-on behavior) and ``False``
    to ``NONE``, so existing ``bool`` callers keep working unchanged.
    """
    if isinstance(dump_passes, PassDumpLevel):
        return dump_passes
    return PassDumpLevel.CONCISE if dump_passes else PassDumpLevel.NONE


class PassManager:
    """Manager for organizing and executing IR transformation passes.

    PassManager maintains a sequence of Pass instances for different optimization
    strategies and executes them in order on a given Program. It delegates to
    a C++ PassPipeline for execution. Instrumentation (verification, logging)
    is handled by PassContext — see passes.PassContext.

    Usage:
        # Get a pre-configured strategy
        pm = PassManager.get_strategy(OptimizationStrategy.Default)
        result = pm.run_passes(program)

        # With property verification via PassContext
        with passes.PassContext([passes.VerificationInstrument(passes.VerificationMode.AFTER)]):
            result = pm.run_passes(program)
    """

    @staticmethod
    def _get_frontend_pass_factories(
        strategy: OptimizationStrategy,
    ) -> tuple[PassFactory, ...]:
        """Build the immutable pass-factory recipe for an optimization strategy."""
        if strategy not in (
            OptimizationStrategy.Default,
            OptimizationStrategy.AutoLayout,
            OptimizationStrategy.AutoLayoutIntermediates,
        ):
            raise ValueError(f"Unsupported optimization strategy: {strategy!r}")
        tensor_prefix_passes: tuple[PassFactory, ...] = (
            passes.lower_graph_for_runtime,
            passes.outline_simt_scopes,
            passes.outline_reg_scopes,
            # Eliminate FunctionType.Inline functions by splicing their bodies at
            # every call site after SIMT region semantics are made explicit. No later pass observes Inline
            # functions or Calls to them.
            passes.inline_functions,
            passes.unroll_loops,
            passes.ctrl_flow_transform,
            passes.convert_to_ssa,
            # Propagate scalar constants (e.g. `CHUNK_K: Scalar[INDEX] = 512`)
            # into downstream expression and type-annotation uses before tile
            # lowering inspects them. Runs post-SSA to exploit single-definition.
            passes.simplify,
            passes.normalize_stmt_structure,
            passes.flatten_call_expr,
        )
        tensor_only_passes: tuple[PassFactory, ...] = (
            passes.outline_hierarchy_scopes,
            passes.outline_graph_scopes,
            passes.outline_incore_scopes,
            passes.outline_cluster_scopes,
            passes.deduplicate_outlined_kernels,
            passes.convert_tensor_to_tile_ops,
            passes.optimize_orch_tensors,
        )
        return tensor_prefix_passes + tensor_only_passes

    @classmethod
    def get_strategy(
        cls,
        strategy: OptimizationStrategy = OptimizationStrategy.Default,
        *,
        analyze_auto_scopes_for_deps: bool = False,
        backend: _backend_core.Backend | None = None,
        input_layout_policy: InputLayoutPolicy | None = None,
        host_world_size: int | None = None,
    ) -> "PassManager":
        """Get a PassManager configured for the specified strategy.

        Args:
            strategy: The optimization strategy to use (default: Default)
            backend: Backend that supplies the lowering passes. Defaults to the active target.
            analyze_auto_scopes_for_deps: If True, enable compiler-derived task
                dependency analysis for AUTO runtime scopes. The default stays
                False so runtime AUTO tracking remains the only AUTO-scope
                dependency mechanism. User-written manual scopes are skipped:
                they do not get compiler deps or automatic NoDep/OutputExisting
                direction rewrites.

        Returns:
            A PassManager instance configured with the appropriate passes
        """
        return cls(
            strategy,
            backend=backend,
            input_layout_policy=input_layout_policy,
            host_world_size=host_world_size,
            analyze_auto_scopes_for_deps=analyze_auto_scopes_for_deps,
        )

    def __init__(
        self,
        strategy: OptimizationStrategy,
        *,
        analyze_auto_scopes_for_deps: bool = False,
        backend: _backend_core.Backend | None = None,
        input_layout_policy: InputLayoutPolicy | None = None,
        host_world_size: int | None = None,
    ):
        """Initialize PassManager with a specific strategy.

        Args:
            strategy: The optimization strategy to use
            backend: Backend that supplies the lowering passes. Defaults to the active target.
            analyze_auto_scopes_for_deps: If True, enable compiler-derived task
                dependency analysis for AUTO runtime scopes.
        """
        self.strategy = strategy
        self.analyze_auto_scopes_for_deps = analyze_auto_scopes_for_deps

        # DSA_RP consumes the allocation identities produced by
        # MaterializeSemanticAliases and performs lifetime reuse itself in
        # AllocateMemoryAddr, so it skips only the legacy MemoryReuse pass.
        # PTOAS skips both legacy reuse and address assignment.
        # MaterializeSemanticAliases still runs, so semantics-required aliasing
        # (loop-carried accumulators, in-place ops) is preserved as a shared
        # MemRef that codegen renders as one tile_buf handle — ptoas cannot
        # recover that from independent addr-less allocs. Read here because
        # __init__ runs inside the compile() PassContext (see compile.py).
        ctx = passes.PassContext.current()
        # The construction-time planner fixes the pass list: DSA_RP drops
        # MemoryReuse, while PTOAS drops MemoryReuse + AllocateMemoryAddr.
        # Storage planning and lowering read the planner at execution time, so
        # run_passes requires it to match the planner that selected this recipe.
        # Otherwise, the pass list could retain legacy planning passes while
        # execution requests a different allocation route. AutoTile also uses
        # the active planner to retain automatic dbC only for PTOAS.
        self._construction_planner = ctx.get_memory_planner() if ctx else passes.MemoryPlanner.PYPTO
        self._construction_buffer_ir = ctx.get_enable_buffer_ir() if ctx else True
        self._pipeline = passes.PassPipeline()
        for factory in self._get_frontend_pass_factories(strategy):
            self._pipeline.add_pass(factory())

        if backend is None:
            backend = self._active_backend()
        self._construction_backend = backend
        options = _backend_core.BackendLoweringOptions(
            self._construction_planner, self._construction_buffer_ir, analyze_auto_scopes_for_deps
        )
        if strategy == OptimizationStrategy.Default:
            if input_layout_policy is not None:
                raise ValueError("input_layout_policy requires an AutoLayout strategy")
        else:
            policy = input_layout_policy or InputLayoutPolicy(nz_inputs=())
            options.reselect_internal_layouts = strategy == OptimizationStrategy.AutoLayoutIntermediates
            options.defer_nz_blocking = bool(policy.nz_inputs)
            options.auto_layout = passes.auto_layout(
                nz_inputs=policy.nz_inputs,
                reusable_tensors=policy.reusable_tensors,
                expected_uses=policy.expected_uses,
                steady_state=policy.steady_state,
                host_world_size=host_world_size,
                reselect_internal_layouts=options.reselect_internal_layouts,
            )
        backend.populate_lowering_passes(self._pipeline, options)

    @staticmethod
    def _active_backend() -> _backend_core.Backend:
        ctx = passes.PassContext.current()
        backend = ctx.try_get_backend() if ctx is not None else None
        if backend is None:
            # Standalone pipeline inspection must leave global target selection untouched.
            backend = (
                _backend_core.get_backend()
                if _backend_core.is_backend_configured()
                else _backend_core.get_backend_instance(_backend_core.BackendType.Ascend910)
            )
        return backend

    @property
    def passes(self) -> tuple[passes.Pass, ...]:
        """Get the pipeline's passes in execution order as an immutable snapshot."""
        return tuple(self._pipeline.get_passes())

    @property
    def pass_names(self) -> list[str]:
        """Get pass names derived from the pipeline's actual Pass instances."""
        return self._pipeline.get_pass_names()

    def _check_planner_consistency(self) -> None:
        """Reject backend, memory-planner or Buffer IR mode changes after construction.

        The pass list is fixed at construction: DSA_RP drops ``MemoryReuse`` and
        PTOAS also drops ``AllocateMemoryAddr``. Storage planning and lowering
        read ``GetMemoryPlanner()`` at execution time. Constructing under one planner
        and running under another would therefore combine the wrong pass list
        with the chosen lowering. ``compile()`` builds and runs under one
        context, so this guard only catches direct PassManager misuse. The Buffer
        IR mode also fixes which storage verifiers are present and must match.
        """
        ctx = passes.PassContext.current()
        if self._active_backend() is not self._construction_backend:
            raise RuntimeError(
                "PassManager backend changed after construction. Build and run it under the same backend."
            )
        run_planner = ctx.get_memory_planner() if ctx else passes.MemoryPlanner.PYPTO
        run_buffer_ir = ctx.get_enable_buffer_ir() if ctx else True
        if run_buffer_ir != self._construction_buffer_ir:
            raise RuntimeError(
                "PassManager enable_buffer_ir changed after construction. Build and run the "
                "PassManager inside the same PassContext."
            )
        if run_planner != self._construction_planner:
            raise RuntimeError(
                f"PassManager was constructed under memory_planner={self._construction_planner!r} "
                f"(which fixed whether MemoryReuse/AllocateMemoryAddr are in the pipeline) but is "
                f"being run under memory_planner={run_planner!r}. Build the PassManager inside the "
                f"same PassContext it is run in (compile() does this)."
            )

    def run_passes(
        self,
        input_ir: core_ir.Program,
        dump_ir: "bool | PassDumpLevel" = False,
        output_dir: str | None = None,
        prefix: str = "pl",
    ) -> core_ir.Program:
        """Execute all passes in sequence on a Program.

        Args:
            input_ir: Input Program to transform
            dump_ir: Per-pass dump control. Accepts a :class:`PassDumpLevel`
                (``NONE`` / ``CONCISE`` / ``EXPLICIT``) or a ``bool``
                (``True`` -> ``CONCISE``, ``False`` -> ``NONE``). Default: no dump.
            output_dir: Directory to dump IR files. Required when dumping.
            prefix: Module prefix for python_print (default: 'pl')

        Returns:
            Transformed Program after all passes have been applied

        Raises:
            ValueError: If dumping is enabled but output_dir is None
            RuntimeError: If the run-time memory planner or Buffer IR mode differs
                from the configuration used to construct the PassManager
                (see _check_planner_consistency).
        """
        self._check_planner_consistency()
        dump_level = coerce_dump_level(dump_ir)
        if dump_level is PassDumpLevel.NONE:
            prof = CompileProfiler.current()
            if prof is not None:
                return self._run_with_profiling(input_ir, prof)
            return self._pipeline.run(input_ir)

        # Dump mode: validate parameters, use CallbackInstrument for IR dumping
        if output_dir is None:
            raise ValueError("output_dir is required when dumping IR")

        if not isinstance(input_ir, core_ir.Program):  # type: ignore[reportUnnecessaryIsInstance]  # defensive; the annotation is the contract
            raise ValueError("dump_ir mode only supports Program input")

        os.makedirs(output_dir, exist_ok=True)

        # EXPLICIT (issue #2088): make each dump self-describing for tile layouts
        # and distributed window buffers.
        explicit_layout = dump_level is PassDumpLevel.EXPLICIT

        # Save frontend IR
        frontend_path = os.path.join(output_dir, "00_frontend.py")
        _write_ir_dump(input_ir, frontend_path, prefix, explicit_layout)

        # Use instrument for IR dumping -- verification handled by C++ pipeline.
        # Snapshot the pipeline-derived names for stable callback indexing during
        # this run. Pass names have no independent Python-side storage.
        pass_names = self.pass_names
        pass_index = 0

        # Resolve diagnostic checks once for post-pass dump.
        ctx = passes.PassContext.current()
        if ctx:
            disabled = ctx.get_disabled_diagnostics()
        else:
            # Match PassContext default: disable UnusedControlFlowResult
            disabled = passes.DiagnosticCheckSet()
            disabled.insert(passes.DiagnosticCheck.UnusedControlFlowResult)
        all_checks = passes.DiagnosticCheckRegistry.get_all_checks()
        effective_checks = all_checks.difference(disabled)

        prof = CompileProfiler.current()
        stage_open = False

        def before_pass_profiling(_pass_obj: passes.Pass, _program: core_ir.Program) -> None:
            nonlocal stage_open
            if prof is not None:
                prof._begin_stage(pass_names[pass_index])
                stage_open = True

        def after_pass(_pass_obj: passes.Pass, program: core_ir.Program) -> None:
            nonlocal pass_index, stage_open
            pass_name = pass_names[pass_index]
            stem = f"{pass_index + 1:02d}_after_{pass_name}"

            # Dump IR
            dump_path = os.path.join(output_dir, f"{stem}.py")
            content = _write_ir_dump(program, dump_path, prefix, explicit_layout)

            # Dump per-pass warnings alongside the IR
            if not effective_checks.empty():
                diags = passes.DiagnosticCheckRegistry.run_checks(
                    effective_checks, passes.DiagnosticPhase.POST_PASS, program
                )
                warn_diags = [d for d in diags if d.severity == passes.DiagnosticSeverity.Warning]
                if warn_diags:
                    dump_filename = os.path.relpath(os.path.join(output_dir, f"{stem}.py"))
                    formatted = _format_warnings(content, dump_filename, warn_diags)
                    warn_path = os.path.join(output_dir, f"{stem}.log")
                    with open(warn_path, "w") as f:
                        f.write(formatted)

            if prof is not None and stage_open:
                prof._end_stage()
                stage_open = False
            pass_index += 1

        extra_instruments: list[passes.PassInstrument] = []
        dump_instrument = passes.CallbackInstrument(after_pass=after_pass, name="IRDump")
        extra_instruments.append(dump_instrument)

        if prof is not None:
            timing_instrument = passes.CallbackInstrument(
                before_pass=before_pass_profiling, name="PipelineProfilingBeforePass"
            )
            extra_instruments.insert(0, timing_instrument)

        # Compose dump instrument with any outer context's instruments and settings.
        # C++ pipeline handles pre-pipeline warnings (LOG_WARN); post-pass warnings
        # are dumped to files by the Python callback above. Override an outer
        # PostPass/Both setting to PrePipeline only to avoid double-executing
        # post-pass warnings; preserve None (explicit silence) and PostPipeline
        # so callers' diagnostic intent isn't reset.
        outer_instruments = list(ctx.get_instruments()) if ctx else []
        level = ctx.get_verification_level() if ctx else passes.get_default_verification_level()
        # Preserve the caller's planner and legacy compatibility flag in the
        # nested dump context. The planner must match the fixed pass list, and
        # dumping IR must not reset caller-visible context state. The flag no
        # longer enables automatic dbC, but remains stored and forwarded.
        mplan = ctx.get_memory_planner() if ctx else passes.MemoryPlanner.PYPTO
        dbc_flag = ctx.get_enable_pypto_l0c_double_buffer() if ctx else False
        runtime = ctx.get_runtime() if ctx else passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
        buffer_ir = ctx.get_enable_buffer_ir() if ctx else True
        software_pipeline = ctx.get_enable_software_pipeline() if ctx else False
        sync = ctx.get_sync_strategy() if ctx else passes.AutoSyncStrategy.EVENT
        outer_phase = ctx.get_diagnostic_phase() if ctx else passes.get_default_diagnostic_phase()
        if outer_phase == passes.DiagnosticPhase.POST_PASS:
            inner_phase = passes.DiagnosticPhase.PRE_PIPELINE
        else:
            inner_phase = outer_phase

        with passes.PassContext(
            [*outer_instruments, *extra_instruments],
            level,
            inner_phase,
            disabled,
            mplan,
            dbc_flag,
            runtime,
            buffer_ir,
            software_pipeline,
            sync_strategy=sync,
        ):
            try:
                return self._pipeline.run(input_ir)
            finally:
                if stage_open and prof is not None:
                    prof._end_stage()

    def _run_with_profiling(self, input_ir: core_ir.Program, prof: CompileProfiler) -> core_ir.Program:
        """Run the pipeline with per-pass timing recorded into *prof*."""
        pass_names = self.pass_names
        pass_index = 0
        stage_open = False

        def before_pass(_pass_obj: passes.Pass, _program: core_ir.Program) -> None:
            nonlocal pass_index, stage_open
            prof._begin_stage(pass_names[pass_index])
            stage_open = True

        def after_pass(_pass_obj: passes.Pass, _program: core_ir.Program) -> None:
            nonlocal pass_index, stage_open
            if stage_open:
                prof._end_stage()
                stage_open = False
            pass_index += 1

        timing_instrument = passes.CallbackInstrument(
            before_pass=before_pass, after_pass=after_pass, name="PipelineProfiling"
        )
        ctx = passes.PassContext.current()
        outer_instruments = list(ctx.get_instruments()) if ctx else []
        level = ctx.get_verification_level() if ctx else passes.get_default_verification_level()
        # Preserve the planner, runtime ABI, and stored legacy compatibility
        # flag just as the dump path does. Profiling must not change planning
        # or reset context state; the flag no longer enables automatic dbC.
        mplan = ctx.get_memory_planner() if ctx else passes.MemoryPlanner.PYPTO
        dbc_flag = ctx.get_enable_pypto_l0c_double_buffer() if ctx else False
        runtime = ctx.get_runtime() if ctx else passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
        buffer_ir = ctx.get_enable_buffer_ir() if ctx else True
        software_pipeline = ctx.get_enable_software_pipeline() if ctx else False
        sync = ctx.get_sync_strategy() if ctx else passes.AutoSyncStrategy.EVENT
        dphase = ctx.get_diagnostic_phase() if ctx else passes.get_default_diagnostic_phase()
        if ctx:
            disabled = ctx.get_disabled_diagnostics()
        else:
            disabled = passes.DiagnosticCheckSet()
            disabled.insert(passes.DiagnosticCheck.UnusedControlFlowResult)

        with passes.PassContext(
            [*outer_instruments, timing_instrument],
            level,
            dphase,
            disabled,
            mplan,
            dbc_flag,
            runtime,
            buffer_ir,
            software_pipeline,
            sync_strategy=sync,
        ):
            try:
                return self._pipeline.run(input_ir)
            finally:
                if stage_open:
                    prof._end_stage()

    def get_pass_names(self) -> list[str]:
        """Get the names of all passes in this manager.

        Returns:
            Pass names derived from the underlying pipeline
        """
        return self._pipeline.get_pass_names()
