# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Unit tests for the DeriveCallDirections pass and its CallDirectionsResolved verifier.

Every transform test follows the project-standard Before/After/Expected pattern:
the ``Before`` program is run through ``passes.derive_call_directions()`` to
produce ``After``, and the result is compared with ``Expected`` via
``ir.assert_structural_equal``. Nothing the pass produces is asserted by poking
at individual IR fields — each output is spelled out in an ``Expected`` program:

* Derived call-site directions appear as ``attrs={"arg_directions":
  [pl.adir.<name>, ...]}`` (the printer's own rendering, which round-trips
  through the parser).
* A ``pl.no_dep(arg)`` marker additionally appears as ``"arg_direction_overrides":
  [<index>, ...]`` in the same attrs dict — the pass keeps the marker attr and
  overwrites the derived direction at each listed slot with ``pl.adir.no_dep``.
* Phase-0 wrapper materialization appears in the *signature*: a Group/Spmd
  wrapper param that ``Before`` declares as a bare tensor carries ``pl.Out`` /
  ``pl.InOut`` in ``Expected``.

The kernel bodies in ``Expected`` are written in their post-lowering form
(``pl.tile.load`` / ``pl.tensor.create`` / explicit ``level`` and ``role``)
because the DSL frontend lowers ``pl.load`` / ``pl.create_tensor`` and infers
the function ``level`` / ``role`` before the pass runs.

The verifier tests (``TestVerify*``) are accept/reject tests over deliberately
ill-formed IR, so they assert on the raised error rather than on an ``Expected``
program.
"""

import pypto
import pypto.language as pl
import pytest
from pypto import DataType, ir, passes
from pypto.pypto_core import passes as _core_passes


def _verify_call_directions(program):
    """Run the CallDirectionsResolved property verifier on *program*.

    Replaces the now-deleted ``passes.verify_call_directions()`` pass: the
    integrity of ``Call.attrs['arg_directions']`` is now a verifiable IR property
    (``IRProperty.CallDirectionsResolved``) auto-checked by the pipeline.
    """
    props = _core_passes.IRPropertySet()
    props.insert(_core_passes.IRProperty.CallDirectionsResolved)
    _core_passes.PropertyVerifierRegistry.verify_or_throw(props, program)


# ---------------------------------------------------------------------------
# Derive pass: per-direction matrix
# ---------------------------------------------------------------------------


class TestDeriveDirectionMatrix:
    """One test per cell of the (callee_dir, arg_origin) mapping table."""

    def test_in_param_tensor_to_input(self):
        """Callee In + tensor argument → Input.

        Position 0 is callee In + tensor; ``x`` is a ``main`` parameter, so the
        callee In keeps ``Input``.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, dst)
                return pl.assemble(destination, r, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.kernel(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_inout_param_tensor_to_inout(self):
        """Callee InOut + tensor argument → InOut."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                t2: pl.Tile[[64], pl.FP32] = pl.tile.add(t, t)
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t2, [0], x)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x)
                return pl.assemble(destination, r, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(self, x: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                t2 = pl.tile.add(t, t)
                ret = pl.tile.store(t2, [0], x)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.kernel(x, attrs={"arg_directions": [pl.adir.inout]})
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_out_param_external_buffer_to_output_existing(self):
        """Callee Out + arg rooted at a function param → OutputExisting."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, dst)
                return pl.assemble(destination, r, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.kernel(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_out_param_local_buffer_kept_output_existing(self):
        """Callee Out + single-write locally allocated buffer → OutputExisting.

        A buffer that is allocated locally and written to by exactly one Call at
        top level (no sequential ancestor, no prior writer-unit in the same
        scope) does not need the WAW chaining that ``InOut`` provides; keeping
        it as ``OutputExisting`` lets the runtime treat the slot as an ordinary
        output and avoids the spurious dependency that would otherwise serialize
        the task with subsequent siblings.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, local)
                return pl.assemble(destination, r, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                r = self.kernel(x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_two_calls_top_level_second_promoted(self):
        """Two consecutive top-level calls writing the same local root.

        First writer keeps ``OutputExisting`` (no prior writes); the second
        writer hits R-prior and is promoted to ``InOut`` so the runtime can
        chain WAW dependencies on the shared buffer.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                local = self.kernel(x, local)
                local = self.kernel(x, local)
                return pl.assemble(destination, local, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                local = self.kernel(
                    x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]}
                )
                local = self.kernel(x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return pl.assemble(destination, local, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_out_local_in_parallel_keeps_output_existing(self):
        """Single ``pl.parallel`` writer of a local buffer → ``OutputExisting``.

        Regression test for issue #1086: tiled writes inside a ``pl.parallel``
        loop should not be promoted to ``InOut`` just because they happen
        inside a loop, because doing so injects a spurious dependency that
        serializes otherwise independent iterations.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                for _i in pl.parallel(4):
                    local = self.kernel(x, local)
                return pl.assemble(destination, local, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                for _i in pl.parallel(4):
                    local = self.kernel(
                        x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]}
                    )
                return pl.assemble(destination, local, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_fresh_rebind_for_carry_tracks_yielded_buffer(self):
        """A loop return follows the buffer yielded by a rebind carry.

        The loop starts from ``initial`` but yields the distinct ``fresh``
        allocation. The post-loop writer therefore follows the loop's prior
        write to ``fresh`` and must be promoted to ``InOut``. Rooting the return
        at ``initial`` incorrectly classifies it as a first writer.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                initial: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                for _i, (carried,) in pl.range(0, 4, 1, init_values=(initial,)):
                    fresh: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                    fresh_result: pl.Tensor[[64], pl.FP32] = self.kernel(x, fresh)
                    (carried_rv,) = pl.yield_(fresh_result)
                result: pl.Tensor[[64], pl.FP32] = self.kernel(x, carried_rv)
                return pl.assemble(destination, result, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                initial = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                for _i, (carried,) in pl.range(0, 4, 1, init_values=(initial,)):
                    fresh = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                    fresh_result = self.kernel(
                        x, fresh, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]}
                    )
                    (carried_rv,) = pl.yield_(fresh_result)
                result = self.kernel(x, carried_rv, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return pl.assemble(destination, result, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_fresh_rebind_while_carry_tracks_yielded_buffer(self):
        """``WhileStmt`` return roots follow fresh yielded allocations too."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                keep_going: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                initial: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                for (carried,) in pl.while_(init_values=(initial,)):
                    pl.cond(keep_going)
                    fresh: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                    fresh_result: pl.Tensor[[64], pl.FP32] = self.kernel(x, fresh)
                    (carried_rv,) = pl.yield_(fresh_result)
                result: pl.Tensor[[64], pl.FP32] = self.kernel(x, carried_rv)
                return pl.assemble(destination, result, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                keep_going: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                initial = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                for (carried,) in pl.while_(init_values=(initial,)):
                    pl.cond(keep_going)
                    fresh = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                    fresh_result = self.kernel(
                        x, fresh, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]}
                    )
                    (carried_rv,) = pl.yield_(fresh_result)
                result = self.kernel(x, carried_rv, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return pl.assemble(destination, result, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_if_result_rebind_in_loop_is_conservative(self):
        """A loop yield may carry an IfStmt result rooted in either branch.

        The post-loop write cannot be classified as a first writer of one
        arbitrarily selected branch root, so it must remain ``InOut``.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                initial: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                for i, (carried,) in pl.range(0, 4, 1, init_values=(initial,)):
                    lhs: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                    rhs: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                    lhs_result: pl.Tensor[[64], pl.FP32] = self.kernel(x, lhs)
                    rhs_result: pl.Tensor[[64], pl.FP32] = self.kernel(x, rhs)
                    if i == 0:
                        selected: pl.Tensor[[64], pl.FP32] = pl.yield_(lhs_result)
                    else:
                        selected: pl.Tensor[[64], pl.FP32] = pl.yield_(rhs_result)
                    (carried_rv,) = pl.yield_(selected)
                result: pl.Tensor[[64], pl.FP32] = self.kernel(x, carried_rv)
                return pl.assemble(destination, result, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                initial = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                for i, (carried,) in pl.range(0, 4, 1, init_values=(initial,)):
                    lhs = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                    rhs = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                    lhs_result = self.kernel(x, lhs, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                    rhs_result = self.kernel(x, rhs, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                    if i == 0:
                        selected = pl.yield_(lhs_result)
                    else:
                        selected = pl.yield_(rhs_result)
                    (carried_rv,) = pl.yield_(selected)
                result = self.kernel(x, carried_rv, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return pl.assemble(destination, result, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_two_parallel_loops_promote_only_second(self):
        """Two consecutive ``pl.parallel`` loops writing the same root.

        The first loop is the only writer-unit at its scope and stays
        ``OutputExisting``; the second loop hits R-prior and is promoted to
        ``InOut`` so the cross-loop WAW dependency is preserved.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                for _i in pl.parallel(4):
                    local = self.kernel(x, local)
                for _j in pl.parallel(4):
                    local = self.kernel(x, local)
                return pl.assemble(destination, local, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                for _i in pl.parallel(4):
                    local = self.kernel(
                        x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]}
                    )
                for _j in pl.parallel(4):
                    local = self.kernel(x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return pl.assemble(destination, local, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_seq_inside_parallel_keeps_inout(self):
        """``pl.range`` (sequential) inside ``pl.parallel`` triggers R-seq.

        Even if the inner sequential loop is the only writer-unit, the
        sequential ancestor forces ``InOut`` so cross-iteration WAW chains in
        the inner loop body are preserved.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                for _i in pl.parallel(4):
                    for _j in pl.range(4):
                        local = self.kernel(x, local)
                return pl.assemble(destination, local, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                for _i in pl.parallel(4):
                    for _j in pl.range(4):
                        local = self.kernel(
                            x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]}
                        )
                return pl.assemble(destination, local, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_parallel_inside_seq_keeps_inout(self):
        """``pl.parallel`` inside ``pl.range`` still triggers R-seq.

        The outer sequential loop is enough for R-seq, regardless of the kind
        of inner loops it contains.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                for _i in pl.range(4):
                    for _j in pl.parallel(4):
                        local = self.kernel(x, local)
                return pl.assemble(destination, local, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                for _i in pl.range(4):
                    for _j in pl.parallel(4):
                        local = self.kernel(
                            x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]}
                        )
                return pl.assemble(destination, local, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_top_level_call_then_parallel_promoted(self):
        """Top-level writer followed by ``pl.parallel`` writer hits R-prior.

        Mirror of the ``k2(local) for _ in pl.parallel: k1(local)`` scenario:
        the first call is the sole writer-unit, the parallel loop sees a
        prior writer-unit at sibling scope and is therefore promoted.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                local = self.kernel(x, local)
                for _i in pl.parallel(4):
                    local = self.kernel(x, local)
                return pl.assemble(destination, local, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                local = self.kernel(
                    x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]}
                )
                for _i in pl.parallel(4):
                    local = self.kernel(x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return pl.assemble(destination, local, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_while_keeps_inout(self):
        """``while`` loop body triggers R-seq (sequential writer-unit).

        ``WhileStmt`` is treated like a sequential for loop: the body may run
        any number of iterations, so cross-iteration WAW dependencies must be
        preserved by promoting Out → InOut.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INDEX],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                i: pl.Scalar[pl.INDEX] = 0
                while i < n:
                    local = self.kernel(x, local)
                    i = i + 1
                return pl.assemble(destination, local, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                n: pl.Scalar[pl.INDEX],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                i: pl.Scalar[pl.INDEX] = 0
                while i < n:
                    local = self.kernel(x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                    i = i + 1
                return pl.assemble(destination, local, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_if_first_writer_keeps_output_existing(self):
        """First writer inside an ``if`` branch is the only writer-unit.

        With no prior writer and no sequential ancestor, the call inside the
        branch keeps ``OutputExisting``. Each branch is analyzed against an
        independent ``seen_roots`` snapshot from the enclosing scope.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                flag: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                if flag:
                    local = self.kernel(x, local)
                return pl.assemble(destination, local, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                flag: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                if flag:
                    local = self.kernel(
                        x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]}
                    )
                return pl.assemble(destination, local, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_if_after_top_level_writer_promoted(self):
        """``if`` branch following a top-level writer hits R-prior.

        The outer scope's prior-writer set already contains the local root
        when the ``if`` is entered, so the branch's snapshot starts with the
        root in ``seen``; the call inside is no longer the first writer.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                flag: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                local = self.kernel(x, local)
                if flag:
                    local = self.kernel(x, local)
                return pl.assemble(destination, local, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                flag: pl.Scalar[pl.BOOL],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                local = self.kernel(
                    x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]}
                )
                if flag:
                    local = self.kernel(x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return pl.assemble(destination, local, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_out_param_external_buffer_in_seq_loop_promoted(self):
        """R-seq on external root: writes inside ``pl.range`` promote to ``InOut``.

        ``dst`` is rooted at the enclosing ``main`` parameter (not locally
        allocated), but the sequential ancestor still requires WAW chaining
        across iterations — same as for local roots.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for _i in pl.range(4):
                    dst = self.kernel(x, dst)
                return pl.assemble(destination, dst, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for _i in pl.range(4):
                    dst = self.kernel(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return pl.assemble(destination, dst, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_out_param_variable_offset_store_in_seq_loop_promoted(self):
        """R-seq: a callee Out written via a parameter-dependent ``tile.store``
        offset is still promoted to ``InOut`` inside a sequential loop.

        An earlier "disjoint variable-offset store" exception kept such a call
        as ``OutputExisting``, assuming a parameter-keyed offset implies the
        per-iteration writes are disjoint. That exception was unsound — it never
        checked offset stride vs. tile extent, offset injectivity, or other
        write paths to the same buffer — so it was removed. R-seq now promotes
        unconditionally; any genuinely-disjoint optimization must be
        reintroduced behind a sound dependence analysis.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                offset: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[256], pl.FP32]],
            ) -> pl.Tensor[[256], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[256], pl.FP32] = pl.store(t, [offset], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[256], pl.FP32],
                destination: pl.Out[pl.Tensor[[256], pl.FP32]],
            ) -> pl.Tensor[[256], pl.FP32]:
                for _i in pl.range(4):
                    dst = self.kernel(x, _i * 64, dst)
                return pl.assemble(destination, dst, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                offset: pl.Scalar[pl.INDEX],
                out: pl.Out[pl.Tensor[[256], pl.FP32]],
            ) -> pl.Tensor[[256], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [offset], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[256], pl.FP32],
                destination: pl.Out[pl.Tensor[[256], pl.FP32]],
            ) -> pl.Tensor[[256], pl.FP32]:
                for _i in pl.range(4):
                    dst = self.kernel(
                        x,
                        _i * 64,
                        dst,
                        attrs={"arg_directions": [pl.adir.input, pl.adir.scalar, pl.adir.inout]},
                    )
                return pl.assemble(destination, dst, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_out_param_external_buffer_two_writes_second_promoted(self):
        """R-prior on external root: a prior writer-unit promotes the second to ``InOut``.

        Two consecutive top-level calls writing into the same enclosing-param
        destination. The first stays ``OutputExisting`` (no prior writer); the
        second sees the first as a prior writer and is promoted, mirroring the
        ``test_two_calls_top_level_second_promoted`` semantics for local roots.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                dst = self.kernel(x, dst)
                dst = self.kernel(x, dst)
                return pl.assemble(destination, dst, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                dst = self.kernel(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                dst = self.kernel(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return pl.assemble(destination, dst, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_reshaped_aliases_share_prior_writer(self):
        """Two full-buffer reshapes of one destination share a write dependency."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 64], pl.FP32]:
                tile = pl.load(x, [0, 0], [1, 64])
                return pl.store(tile, [0, 0], out)

            @pl.function
            def main(self, x: pl.Tensor[[1, 64], pl.FP32], dst: pl.Tensor[[64], pl.FP32]):
                first = pl.reshape(dst, [1, 64])
                self.kernel(x, first)
                second = pl.reshape(dst, [1, 64])
                self.kernel(x, second)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[1, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[1, 64], pl.FP32]],
            ) -> pl.Tensor[[1, 64], pl.FP32]:
                tile = pl.tile.load(x, [0, 0], [1, 64], [1, 64])
                return pl.tile.store(tile, [0, 0], out)

            @pl.function
            def main(self, x: pl.Tensor[[1, 64], pl.FP32], dst: pl.Tensor[[64], pl.FP32]):
                first = pl.reshape(dst, [1, 64])
                self.kernel(x, first, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                second = pl.reshape(dst, [1, 64])
                self.kernel(x, second, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    @pytest.mark.parametrize("tuple_return", [False, True])
    def test_return_with_no_shape_matched_root_preserves_prior_write(self, tuple_return):
        """A view return keeps ordering even when its known root has a different shape."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Orchestration)
            def forward(
                self,
                base: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                view: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                return view

            @pl.function(type=pl.FunctionType.Orchestration)
            def write(self, value: pl.Out[pl.Tensor[[1, 128], pl.FP32]]) -> pl.Tensor[[1, 128], pl.FP32]:
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, b: pl.Tensor[[2, 64], pl.FP32]):
                flat = pl.reshape(b, [1, 128])
                pair = (flat, flat)
                alias = pair[0]
                returned = self.forward(b, alias)
                self.write(returned)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.Orchestration)
            def forward(
                self,
                base: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
                view: pl.Out[pl.Tensor[[1, 128], pl.FP32]],
            ) -> pl.Tensor[[1, 128], pl.FP32]:
                return view

            @pl.function(type=pl.FunctionType.Orchestration)
            def write(self, value: pl.Out[pl.Tensor[[1, 128], pl.FP32]]) -> pl.Tensor[[1, 128], pl.FP32]:
                return value

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, b: pl.Tensor[[2, 64], pl.FP32]):
                flat = pl.reshape(b, [1, 128])
                pair = (flat, flat)
                alias = pair[0]
                returned = self.forward(
                    b, alias, attrs={"arg_directions": [pl.adir.output_existing, pl.adir.output_existing]}
                )
                self.write(returned, attrs={"arg_directions": [pl.adir.inout]})

        def with_tuple_return(program):
            source = ir.python_print(program)
            begin = source.index("    def forward(")
            end = source.index("\n    @pl.function(", begin)
            forward = source[begin:end]
            tensor = "pl.Tensor[[1, 128], pl.FP32]"
            forward = forward.replace(f"-> {tensor}:", f"-> tuple[{tensor}, pl.Scalar[pl.INT64]]:")
            forward = forward.replace("        return view", "        return view, 1")
            source = source[:begin] + forward + source[end:]
            return pl.parse_program(
                source.replace(f"        returned: {tensor} =", "        returned, _marker =")
            )

        before, expected = (
            (with_tuple_return(Before), with_tuple_return(Expected)) if tuple_return else (Before, Expected)
        )
        after = passes.derive_call_directions()(before)
        ir.assert_structural_equal(after, expected)

    def test_out_param_enclosing_inout_declaration_promoted(self):
        """R-enclosing: explicit ``pl.InOut`` on the enclosing param promotes to ``InOut``.

        Even when neither R-seq nor R-prior fire (single call, no sequential
        ancestor, first writer in scope), an explicit ``pl.InOut`` declaration
        on the enclosing function's parameter must be honored — the function
        effectively reads the prior caller-supplied value and writes back.

        Regression test for the KV-cache scenario where ``pl.InOut`` declared
        at top level was being collapsed to ``add_output`` in cpp codegen.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.InOut[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, dst)
                return r

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.InOut[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.kernel(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return r

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_out_param_enclosing_inout_through_scalar_write_promoted(self):
        """The scalar write's result still resolves to the enclosing InOut root."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, out: pl.Out[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, dst: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                written = pl.write(dst, [0], pl.const(1.0, pl.FP32))
                result = self.kernel(written)
                return result

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, out: pl.Out[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                return out

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, dst: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                written = pl.write(dst, [0], pl.const(1.0, pl.FP32))
                result = self.kernel(written, attrs={"arg_directions": [pl.adir.inout]})
                return result

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_out_param_enclosing_inout_in_parallel_loop_promoted(self):
        """R-enclosing wins even when wrapped in ``pl.parallel``.

        Mirrors the qwen3 KV-cache call site: the kernel is invoked once
        inside an outer ``pl.parallel`` loop, the buffer root traces back
        through the loop's iter binding to a ``pl.InOut`` parameter on the
        enclosing function. Neither R-seq nor R-prior fire here, so this
        case is the canonical motivator for R-enclosing.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.InOut[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for _i in pl.parallel(4):
                    dst = self.kernel(x, dst)
                return dst

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.InOut[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                for _i in pl.parallel(4):
                    dst = self.kernel(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]})
                return dst

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_builtin_calls_left_untouched(self):
        """tensor.create / tile.* are builtin and keep arg_directions empty.

        Only the user ``kernel`` call gets an ``arg_directions`` vector; the
        ``tensor.create`` / ``tile.load`` / ``tile.store`` builtins keep their
        legacy empty ``arg_directions`` (no ``attrs`` is emitted for them).
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, local)
                return pl.assemble(destination, r, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local = pl.tensor.create([64], dtype=pl.FP32, layout=pl.TensorLayout.ND)
                r = self.kernel(x, local, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)


# ---------------------------------------------------------------------------
# Derive pass: idempotency and stability
# ---------------------------------------------------------------------------


class TestDeriveIdempotent:
    """Running derive twice produces structurally identical IR."""

    def test_idempotent(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, local)
                return pl.assemble(destination, r, [0])

        once = passes.derive_call_directions()(Prog)
        twice = passes.derive_call_directions()(once)
        ir.assert_structural_equal(once, twice)


# ---------------------------------------------------------------------------
# Derive pass: explicit call-site directions are preserved
# ---------------------------------------------------------------------------


class TestDerivePreservesExplicit:
    """Pre-populated Call.attrs['arg_directions'] is treated as authoritative."""

    def test_explicit_directions_not_overwritten(self):
        # ``Before`` pre-populates the Out-param slot with ``Output``
        # (runtime-allocation semantics). The derive pass would otherwise emit
        # ``OutputExisting`` for an external/param-rooted destination, so the
        # ``After == Before`` check confirms the explicit call-site choice
        # survives instead of being overwritten.
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(
                    x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.output]}
                )
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        # Explicit directions survive untouched: After is structurally Before.
        ir.assert_structural_equal(After, Before)


# ---------------------------------------------------------------------------
# Derive pass: Submit (pl.submit) call-like nodes
# ---------------------------------------------------------------------------
#
_SUBMIT_SPAN = ir.Span.unknown()


def _t64():
    """Shared [64] FP32 tensor type for the Submit deps case."""
    return ir.TensorType([64], DataType.FP32)


class TestDeriveSubmit:
    """Before/After coverage for the dedicated Submit handler.

    The pass derives ``arg_directions`` for a ``Submit`` but PRESERVES the
    Submit kind (pass-submit-awareness.md rule 3): a plain ``Call`` must carry
    its callee's declared return type, whereas a Submit's type is the
    TASK_ID-augmented ``Tuple[<outputs>..., Scalar[TASK_ID]]``. Lowering
    Submit -> Call here used to leave a malformed plain Call carrying that
    Tuple type, which could not survive print -> reparse. Keeping the Submit
    makes the printer emit ``pl.submit(...)`` — which round-trips — so these
    tests run under the default ``PassContext`` (the repo conftest's
    ``PYPTO_VERIFY_LEVEL=roundtrip`` print -> parse -> structural_equal
    instrument is exercised, not suppressed). ``deps_`` stays a typed field on
    the rewritten Submit; downstream consumers funnel through
    ``SubmitToCallView`` where they need the Call-shaped view.
    """

    def test_submit_with_deps_preserves_submit_with_arg_directions(self):
        """A ``pl.submit(..., deps=[t])`` keeps its dep edge AND the Submit kind
        while getting ``arg_directions`` derived.

        Callee ``consumer(x: In)`` returns its input. The Submit carries one
        TaskId dep ``t``. The handler (pass-submit-awareness rule items 2-3):
          * preserves Submit-ness, keeping ``deps_=[t]`` as the typed field
            (rule 3) rather than re-encoding it as a ``manual_dep_edges`` Call
            attr; and
          * derives ``arg_directions=[Input]`` for the single In tensor arg.
        The rewritten Submit round-trips as ``pl.submit(self.consumer, a,
        deps=[t], attrs={"arg_directions": [...]})``.
        """
        span = _SUBMIT_SPAN

        def build_consumer():
            x = ir.Var("x", _t64(), span)
            return ir.Function(
                "consumer",
                [(x, ir.ParamDirection.In)],
                [_t64()],
                ir.ReturnStmt([x], span),
                span,
                ir.FunctionType.InCore,
            )

        submit_ret = ir.TupleType([_t64(), ir.ScalarType(DataType.TASK_ID)])

        # --- Before: res = pl.submit(self.consumer, a, deps=[t]) ---
        a = ir.Var("a", _t64(), span)
        t = ir.Var("t", ir.ScalarType(DataType.TASK_ID), span)
        res = ir.Var("res", submit_ret, span)
        submit = ir.Submit(ir.GlobalVar("consumer"), [a], [t], submit_ret, span)
        before_main = ir.Function(
            "main",
            [(a, ir.ParamDirection.In), (t, ir.ParamDirection.In)],
            [submit_ret],
            ir.SeqStmts([ir.AssignStmt(res, submit, span), ir.ReturnStmt([res], span)], span),
            span,
            ir.FunctionType.Orchestration,
        )
        Before = ir.Program([build_consumer(), before_main], "submit_with_deps", span)

        # --- Expected: Submit preserved with deps=[t] and arg_directions=[Input] ---
        a2 = ir.Var("a", _t64(), span)
        t2 = ir.Var("t", ir.ScalarType(DataType.TASK_ID), span)
        res2 = ir.Var("res", submit_ret, span)
        submit_after = ir.Submit(
            ir.GlobalVar("consumer"),
            [a2],
            [t2],
            {},
            {"arg_directions": [ir.ArgDirection.Input]},
            submit_ret,
            span,
        )
        exp_main = ir.Function(
            "main",
            [(a2, ir.ParamDirection.In), (t2, ir.ParamDirection.In)],
            [submit_ret],
            ir.SeqStmts([ir.AssignStmt(res2, submit_after, span), ir.ReturnStmt([res2], span)], span),
            span,
            ir.FunctionType.Orchestration,
        )
        Expected = ir.Program([build_consumer(), exp_main], "submit_with_deps", span)

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)


# ---------------------------------------------------------------------------
# pl.spmd_submit: Submit + launch spec preserved through DeriveCallDirections
# ---------------------------------------------------------------------------


class TestDeriveSpmdSubmit:
    """Before/Expected coverage for the explicit ``pl.spmd_submit(...)`` form.

    A ``pl.spmd_submit(self.kernel, ..., core_num=N, sync_start=...)`` is an
    ``ir.Submit`` carrying an SPMD launch spec (``core_num`` / ``sync_start``).
    DeriveCallDirections derives ``arg_directions`` for it but MUST keep the
    node a Submit (pass-submit-awareness.md rule 3) — preserving the launch
    spec, the typed ``deps_`` field, and the TASK_ID-augmented Tuple return.
    Lowering to a plain Call would fold the launch spec into attrs and leave a
    Tuple-annotated plain call that cannot survive print -> reparse. Runs under
    the repo conftest's default roundtrip instrument, so ``pl.spmd_submit(...)``
    also round-trips after the pass.
    """

    def test_spmd_submit_launch_spec_and_deps_survive_with_derived_directions(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                r: pl.Tile[[64], pl.FP32] = pl.add(t, t)
                o: pl.Tensor[[64], pl.FP32] = pl.store(r, [0], out)
                return o

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                y: pl.Out[pl.Tensor[[64], pl.FP32]],
                z: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.manual_scope():
                    o1, t1 = pl.spmd_submit(self.kernel, x, y, core_num=8, sync_start=True)
                    o2, t2 = pl.spmd_submit(self.kernel, x, z, core_num=8, deps=[t1])
                return z

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                r: pl.Tile[[64], pl.FP32] = pl.add(t, t)
                o: pl.Tensor[[64], pl.FP32] = pl.store(r, [0], out)
                return o

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                y: pl.Out[pl.Tensor[[64], pl.FP32]],
                z: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                with pl.manual_scope():
                    # Submit kind, launch spec (core_num / sync_start) and deps_
                    # are preserved; only arg_directions=[Input, OutputExisting]
                    # is added (x -> In tensor, y/z -> first-writer Out).
                    o1, t1 = pl.spmd_submit(
                        self.kernel,
                        x,
                        y,
                        core_num=8,
                        sync_start=True,
                        attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]},
                    )
                    o2, t2 = pl.spmd_submit(
                        self.kernel,
                        x,
                        z,
                        core_num=8,
                        deps=[t1],
                        attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]},
                    )
                return z

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)


# ---------------------------------------------------------------------------
# Verify pass: positive case
# ---------------------------------------------------------------------------


class TestVerifyPositive:
    """Verify pass accepts the output of derive."""

    def test_verify_succeeds_after_derive(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                local: pl.Tensor[[64], pl.FP32] = pl.create_tensor([64], dtype=pl.FP32)
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, local)
                return pl.assemble(destination, r, [0])

        out = passes.derive_call_directions()(Prog)
        # Should not raise.
        _verify_call_directions(out)


# ---------------------------------------------------------------------------
# Verify pass: negative cases (manually mutated IR)
# ---------------------------------------------------------------------------


class _RewriteUserCall(ir.IRMutator):
    """Replace every non-builtin Call's arg_directions with *new_dirs*.

    Used only to build deliberately ill-formed IR for the negative verifier
    tests below; well-formed derived directions are exercised via the
    Before/Expected transform tests above.
    """

    def __init__(self, new_dirs):
        super().__init__()
        self._new_dirs = list(new_dirs)

    def visit_call(self, op):
        name = op.op.name
        if name.startswith(("tile.", "tensor.", "system.")):
            return super().visit_call(op)
        new_args = [self.visit_expr(a) for a in op.args]
        attrs = {"arg_directions": list(self._new_dirs)}
        return ir.Call(op.op, new_args, op.kwargs, attrs, op.type, op.span)

    def run(self, program):
        return self.visit_program(program)


class TestVerifyNegative:
    """Verify pass rejects ill-formed Call.attrs['arg_directions'] assignments."""

    @staticmethod
    def _build_program(call_dirs):
        """Build a tiny program whose single user call uses *call_dirs*."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, dst)
                return pl.assemble(destination, r, [0])

        return _RewriteUserCall(call_dirs).run(Prog)

    def test_input_with_output_rejected(self):
        # Position 0 is callee In; using Output there must fail.
        prog = self._build_program([ir.ArgDirection.Output, ir.ArgDirection.OutputExisting])
        with pytest.raises(pypto.Error, match=r"(?i)arg_direction|CallDirectionsResolved"):
            _verify_call_directions(prog)

    def test_out_with_input_rejected(self):
        # Position 1 is callee Out; using Input there must fail.
        prog = self._build_program([ir.ArgDirection.Input, ir.ArgDirection.Input])
        with pytest.raises(pypto.Error, match=r"(?i)arg_direction|CallDirectionsResolved"):
            _verify_call_directions(prog)


class TestVerifyAutoDepsPositive:
    """Verify pass accepts direction rewrites produced by later dependency passes."""

    def test_inout_with_output_existing_is_allowed_after_auto_dep_rewrite(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, x: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                return x

            @pl.function
            def main(
                self, x: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x)
                return pl.assemble(destination, r, [0])

        prog = _RewriteUserCall([ir.ArgDirection.OutputExisting]).run(Prog)
        _verify_call_directions(prog)


# ---------------------------------------------------------------------------
# pl.no_dep override
# ---------------------------------------------------------------------------


class TestNoDepOverride:
    """``pl.no_dep(arg)`` at a kernel call site sets ArgDirection.NoDep at that slot.

    ``pl.no_dep(x)`` is a call-arg marker: the parser strips the wrapper and
    records the marked positions in ``Call.attrs['arg_direction_overrides']``
    (a ``vector<int32_t>`` of arg indices). ``DeriveCallDirections`` derives the
    directions as usual, then overwrites each listed slot with ``NoDep``, and
    leaves the ``arg_direction_overrides`` attr in place. So the post-pass call
    carries BOTH attrs, which is exactly what ``Expected`` spells out: the plain
    (unwrapped) args plus ``attrs={"arg_directions": [...],
    "arg_direction_overrides": [...]}`` — the printer's own rendering of the
    marked call (``arg_directions`` has a bespoke emitter,
    ``arg_direction_overrides`` is emitted generically by ``PrintAttrValue``).
    """

    def test_no_dep_at_marked_slot(self):
        """The marked slot becomes NoDep; the unmarked slots derive normally."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                shared: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                c = self.kernel(a, pl.no_dep(shared), c)
                return c

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return c

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                shared: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                # 0=a Input, 1=shared marked NoDep, 2=c OutputExisting (first
                # writer at top level). The override marker survives the pass.
                c = self.kernel(
                    a,
                    shared,
                    c,
                    attrs={
                        "arg_directions": [pl.adir.input, pl.adir.no_dep, pl.adir.output_existing],
                        "arg_direction_overrides": [1],
                    },
                )
                return c

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_no_no_dep_keeps_input(self):
        """Without a marker the same slot derives to ``Input`` — the control case."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                shared: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                c = self.kernel(a, shared, c)
                return c

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return c

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                shared: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                # No marker, so no ``arg_direction_overrides`` attr at all.
                c = self.kernel(
                    a,
                    shared,
                    c,
                    attrs={"arg_directions": [pl.adir.input, pl.adir.input, pl.adir.output_existing]},
                )
                return c

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_multiple_no_dep_slots(self):
        """Every marked index is overridden — the marker list is not single-slot."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return c

            @pl.function(type=pl.FunctionType.Orchestration)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                c = self.kernel(pl.no_dep(a), pl.no_dep(b), c)
                return c

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return c

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                c: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                c = self.kernel(
                    a,
                    b,
                    c,
                    attrs={
                        "arg_directions": [pl.adir.no_dep, pl.adir.no_dep, pl.adir.output_existing],
                        "arg_direction_overrides": [0, 1],
                    },
                )
                return c

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)

    def test_no_dep_on_inout_param_accepted(self):
        """``NoDep`` overrides an auto-derived ``InOut`` on a callee ``InOut`` param.

        ``NoDep`` is legal on callee ``InOut`` params: the user opts the slot out
        of OverlapMap tracking for both the read and the write side, asserting
        out-of-band that there is no RaW / WaW conflict on the slot. Typical use:
        paged-attention writes whose offset is data-dependent (so the compiler
        cannot prove disjointness) but are guaranteed disjoint by the runtime
        allocation protocol.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return b

            @pl.function(type=pl.FunctionType.Orchestration)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                b = self.kernel(a, pl.no_dep(b))
                return b

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return b

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.InOut[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                # 0=a Input; 1=b marked NoDep, overriding the auto-derived InOut.
                b = self.kernel(
                    a,
                    b,
                    attrs={
                        "arg_directions": [pl.adir.input, pl.adir.no_dep],
                        "arg_direction_overrides": [1],
                    },
                )
                return b

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)
        # The post-pass verifier must also accept NoDep on an InOut param.
        _verify_call_directions(After)

    def test_no_dep_on_out_param_accepted(self):
        """``NoDep`` overrides an auto-derived ``OutputExisting`` on a callee ``Out`` param.

        The write-side analogue of the InOut case: the auto-deriver would pick
        ``OutputExisting`` for a first writer at top level; the override forces
        ``NoDep`` and the verifier accepts it.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return b

            @pl.function(type=pl.FunctionType.Orchestration)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                b = self.kernel(a, pl.no_dep(b))
                return pl.assemble(destination, b, [0, 0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                return b

            @pl.function(type=pl.FunctionType.Orchestration, level=pl.Level.CHIP, role=pl.Role.Orchestrator)
            def orch(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                b: pl.Tensor[[16, 16], pl.FP32],
                destination: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                # 0=a Input; 1=b marked NoDep, overriding the auto-derived
                # OutputExisting.
                b = self.kernel(
                    a,
                    b,
                    attrs={
                        "arg_directions": [pl.adir.input, pl.adir.no_dep],
                        "arg_direction_overrides": [1],
                    },
                )
                return pl.assemble(destination, b, [0, 0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)
        _verify_call_directions(After)


class TestMaterializeWrapperDirections:
    """Phase 0: Group/Spmd wrapper signatures are rewritten to their effective directions.

    A wrapper forwards its params 1:1 to an inner kernel call, but its own
    ``param_directions_`` can still read ``In`` for a param the inner kernel
    writes. ``DeriveCallDirections`` recovers the true direction once and stores
    it in the signature, so every downstream consumer reads
    ``callee.param_directions`` instead of recomputing it.

    The materialized signature is spelled directly in each ``Expected`` (the
    wrapper param carries ``pl.Out`` / ``pl.InOut`` where ``Before`` declared a
    bare tensor), so the rewritten directions are checked structurally rather
    than by inspecting ``func.param_directions``.
    """

    def test_group_wrapper_out_direction_materialized(self):
        """A Group declaring both params In gains Out on the param its kernel writes."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function(type=pl.FunctionType.Group)
            def group(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Tensor[[64], pl.FP32],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, out)
                return r

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.group(x, dst)
                return pl.assemble(destination, r, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            # `out` is now declared Out: the pass wrote the effective direction back.
            @pl.function(type=pl.FunctionType.Group, level=pl.Level.CORE_GROUP, role=pl.Role.SubWorker)
            def group(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.kernel(x, out, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return r

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                # `dst` resolves to OutputExisting because the Group's `out` is
                # now Out; a stale `In` would have left this as Input.
                r = self.group(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)
        _verify_call_directions(After)

        # Re-running on already-materialized IR is a no-op.
        ir.assert_structural_equal(passes.derive_call_directions()(After), After)

    def test_spmd_wrapper_inout_direction_materialized(self):
        """An Spmd wrapper param feeding an InOut kernel param becomes InOut, not In."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(self, acc: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(acc, [0], [64])
                t2: pl.Tile[[64], pl.FP32] = pl.tile.add(t, t)
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t2, [0], acc)
                return ret

            @pl.function(type=pl.FunctionType.Spmd)
            def shard(self, acc: pl.Tensor[[64], pl.FP32]) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(acc)
                return r

            @pl.function
            def main(
                self, acc: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.shard(acc)
                return pl.assemble(destination, r, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(self, acc: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(acc, [0], [64], [64])
                t2 = pl.tile.add(t, t)
                ret = pl.tile.store(t2, [0], acc)
                return ret

            # `acc` is now declared InOut: the pass wrote the effective direction
            # back. A stale `In` would have left both call sites as Input.
            @pl.function(type=pl.FunctionType.Spmd)
            def shard(self, acc: pl.InOut[pl.Tensor[[64], pl.FP32]]) -> pl.Tensor[[64], pl.FP32]:
                r = self.kernel(acc, attrs={"arg_directions": [pl.adir.inout]})
                return r

            @pl.function
            def main(
                self, acc: pl.Tensor[[64], pl.FP32], destination: pl.Out[pl.Tensor[[64], pl.FP32]]
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.shard(acc, attrs={"arg_directions": [pl.adir.inout]})
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)
        _verify_call_directions(After)

    def test_nested_group_chain_propagates_out(self):
        """Group → Group → InCore: the Out direction reaches the outermost wrapper."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function(type=pl.FunctionType.Group)
            def inner(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Tensor[[64], pl.FP32],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.kernel(x, out)
                return r

            @pl.function(type=pl.FunctionType.Group)
            def outer(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Tensor[[64], pl.FP32],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.inner(x, out)
                return r

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.outer(x, dst)
                return pl.assemble(destination, r, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            # Both wrappers now declare `out` as Out — the direction propagated
            # up the whole Group -> Group -> InCore chain.
            @pl.function(type=pl.FunctionType.Group, level=pl.Level.CORE_GROUP, role=pl.Role.SubWorker)
            def inner(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.kernel(x, out, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return r

            @pl.function(type=pl.FunctionType.Group, level=pl.Level.CORE_GROUP, role=pl.Role.SubWorker)
            def outer(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.inner(x, out, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return r

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.outer(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)
        _verify_call_directions(After)

    def test_declared_out_never_demoted_when_no_inner_call_writes_it(self):
        """The merge is monotone: a declared Out survives even with no inner-call evidence.

        ``scratch`` is declared Out but the wrapper's only inner call takes it
        as In. A non-monotone merge would infer ``In`` and write that loss back
        into the signature, silently dropping the write dependency at every
        call site — visible in ``Expected`` as ``main``'s first arg keeping
        ``output_existing`` rather than degrading to ``input``.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                ret: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return ret

            @pl.function(type=pl.FunctionType.Group)
            def group(
                self,
                out: pl.Tensor[[64], pl.FP32],
                scratch: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                # `scratch` is only ever read by the inner call.
                r: pl.Tensor[[64], pl.FP32] = self.kernel(scratch, out)
                return r

            @pl.function
            def main(
                self,
                a: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.group(dst, a)
                return pl.assemble(destination, r, [0])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                ret = pl.tile.store(t, [0], out)
                return ret

            # `scratch` keeps its declared Out (never demoted to In); `out` is
            # promoted In -> Out from the inner call.
            @pl.function(type=pl.FunctionType.Group, level=pl.Level.CORE_GROUP, role=pl.Role.SubWorker)
            def group(
                self,
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
                scratch: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64], pl.FP32], pl.Tensor[[64], pl.FP32]]:
                r = self.kernel(
                    scratch, out, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]}
                )
                return r, scratch

            @pl.function
            def main(
                self,
                a: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                # `a` resolves to OutputExisting *because* group's `scratch`
                # survived as Out — the monotone-merge guarantee, observable at
                # the call site.
                results = self.group(
                    dst, a, attrs={"arg_directions": [pl.adir.output_existing, pl.adir.output_existing]}
                )
                r = results[0]
                return pl.assemble(destination, r, [0])

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)
        _verify_call_directions(After)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.SignatureContractValid)
        passes.verify_properties(props, After, "DeriveCallDirections")

    @pytest.mark.parametrize("packed", [False, True])
    def test_promoted_out_moves_before_same_type_output(self, packed):
        """The old (a, b) payload must stay observable when b becomes InOut."""
        pair = "pl.Tuple" if packed else "tuple"
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def update(self, b: pl.InOut[pl.Tensor[[8], pl.FP32]]):
        return

    @pl.function(type=pl.FunctionType.Group)
    def group(
        self, a: pl.Out[pl.Tensor[[8], pl.FP32]], b: pl.Out[pl.Tensor[[8], pl.FP32]]
    ) -> {pair}[pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32]]:
        self.update(b)
        return a, b

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, a: pl.Out[pl.Tensor[[8], pl.FP32]], b: pl.Out[pl.Tensor[[8], pl.FP32]]
    ) -> tuple[pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32]]:
        with pl.manual_scope():
            first = pl.submit(self.group, a, b)
            done = first[{1 if packed else 2}]
            second = pl.submit(self.group, a, b, deps=[done])
            {"results = second[0]" if packed else ""}
            x = {"results" if packed else "second"}[0]
            y = {"results" if packed else "second"}[1]
        return x, y
""")
        expected = pl.parse_program(f"""
@pl.program
class Expected:
    @pl.function(type=pl.FunctionType.AIV)
    def update(self, b: pl.InOut[pl.Tensor[[8], pl.FP32]]):
        return

    @pl.function(type=pl.FunctionType.Group)
    def group(
        self, b: pl.InOut[pl.Tensor[[8], pl.FP32]], a: pl.Out[pl.Tensor[[8], pl.FP32]]
    ) -> tuple[pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32]]:
        self.update(b, attrs={{"arg_directions": [pl.adir.inout]}})
        return b, a

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, a: pl.Out[pl.Tensor[[8], pl.FP32]], b: pl.Out[pl.Tensor[[8], pl.FP32]]
    ) -> tuple[pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32]]:
        with pl.manual_scope():
            first = pl.submit(
                self.group, b, a, attrs={{"arg_directions": [pl.adir.inout, pl.adir.output_existing]}}
            )
            done = first[2]
            second = pl.submit(
                self.group, b, a, deps=[done], attrs={{"arg_directions": [pl.adir.inout, pl.adir.inout]}}
            )
            {"results = (second[1], second[0])" if packed else ""}
            x = {"results[0]" if packed else "second[1]"}
            y = {"results[1]" if packed else "second[0]"}
        return x, y
""")
        after = passes.derive_call_directions()(before)
        ir.assert_structural_equal(after, expected)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.SignatureContractValid)
        passes.verify_properties(props, after, "DeriveCallDirections")
        _verify_call_directions(after)
        group = after["group"]
        main = after["main"]
        assert group is not None and main is not None
        assert [p.name_hint for p in group.params] == ["b", "a"]
        assert ir.returned_param_indices(group, after) == [0, 1]
        assert ir.returned_param_indices(main, after) == [0, 1]
        ir.assert_structural_equal(passes.derive_call_directions()(after), after)

    @pytest.mark.parametrize("reversed_pair", [False, True])
    def test_packed_variable_preserves_writeback_sources(self, reversed_pair):
        before = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def update(self, b: pl.InOut[pl.Tensor[[8], pl.FP32]]):
        return

    @pl.function(type=pl.FunctionType.Group)
    def group(
        self, a: pl.Out[pl.Tensor[[8], pl.FP32]], b: pl.Out[pl.Tensor[[8], pl.FP32]]
    ) -> pl.Tuple[pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32]]:
        self.update(b)
        res = {"(b, a)" if reversed_pair else "(a, b)"}
        return res

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(
        self, a: pl.Out[pl.Tensor[[8], pl.FP32]], b: pl.Out[pl.Tensor[[8], pl.FP32]]
    ) -> tuple[pl.Tensor[[8], pl.FP32], pl.Tensor[[8], pl.FP32]]:
        pair = self.group(a, b)
        return pair[0], pair[1]
""")
        after = passes.derive_call_directions()(before)
        main, group, update = after["main"], after["group"], after["update"]
        assert main is not None and group is not None and update is not None
        assert [p.name_hint for p in group.params] == ["b", "a"]
        assert ir.returned_param_indices(main, after) == ([1, 0] if reversed_pair else [0, 1])
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.ReturnParamsExplicit)
        props.insert(passes.IRProperty.SignatureContractValid)
        passes.verify_properties(
            props, ir.Program([group, update], "Device", group.span), "DeriveCallDirections"
        )

    def test_direct_return_of_widened_call_runs_once(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def write(self, dst: pl.Out[pl.Tensor[[8], pl.FP32]]):
                return

            @pl.function(type=pl.FunctionType.Group)
            def group(
                self,
                tmp: pl.Tensor[[8], pl.FP32],
                x: pl.Tensor[[8], pl.FP32],
                out: pl.Out[pl.Tensor[[8], pl.FP32]],
            ) -> pl.Tensor[[8], pl.FP32]:
                self.write(tmp)
                return out

            @pl.function(type=pl.FunctionType.Spmd)
            def forward(
                self,
                tmp: pl.Tensor[[8], pl.FP32],
                x: pl.Tensor[[8], pl.FP32],
                out: pl.Out[pl.Tensor[[8], pl.FP32]],
            ) -> pl.Tensor[[8], pl.FP32]:
                result = self.group(tmp, x, out)
                return result

        # Exercise the pre-SSA form even if the parser binds the call first.
        forward = Before["forward"]
        group, write = Before["group"], Before["write"]
        assert forward is not None and group is not None and write is not None
        assert isinstance(forward.body, ir.SeqStmts)
        assign = forward.body.stmts[0]
        assert isinstance(assign, ir.AssignStmt) and isinstance(assign.value, ir.Call)
        direct = ir.Function(
            "forward",
            list(zip(forward.params, forward.param_directions, strict=True)),
            forward.return_types,
            ir.ReturnStmt([assign.value], forward.span),
            forward.span,
            ir.FunctionType.Spmd,
        )
        after = passes.derive_call_directions()(ir.Program([write, group, direct], "Direct", forward.span))
        wrapper = after["forward"]
        assert wrapper is not None
        assert isinstance(wrapper.body, ir.SeqStmts)
        launch, projection, ret = wrapper.body.stmts
        assert isinstance(launch, ir.AssignStmt) and isinstance(launch.value, ir.Call)
        assert launch.value.op.name == "group"
        assert isinstance(projection, ir.AssignStmt) and isinstance(projection.value, ir.TupleGetItemExpr)
        assert projection.value.tuple is launch.var and projection.value.index == 1
        assert isinstance(ret, ir.ReturnStmt)
        assert ir.returned_param_indices(wrapper, after) == [1, 2]

    def test_first_writeback_preserves_empty_tuple_payload(self):
        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def write(self, dst: pl.Out[pl.Tensor[[8], pl.FP32]]):
                return

            @pl.function(type=pl.FunctionType.Group)
            def group(self, dst: pl.Tensor[[8], pl.FP32]) -> pl.Tuple[()]:
                self.write(dst)
                empty = ()
                return empty

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, dst: pl.Out[pl.Tensor[[8], pl.FP32]]):
                with pl.manual_scope():
                    launch = pl.submit(self.group, dst)
                    _payload = launch[0]
                    done = launch[1]
                    _fence = pl.system.task_dummy(deps=[done])

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def write(self, dst: pl.Out[pl.Tensor[[8], pl.FP32]]):
                return

            @pl.function(type=pl.FunctionType.Group)
            def group(self, dst: pl.Out[pl.Tensor[[8], pl.FP32]]) -> pl.Tensor[[8], pl.FP32]:
                self.write(dst, attrs={"arg_directions": [pl.adir.output_existing]})
                _empty = ()
                return dst

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(self, dst: pl.Out[pl.Tensor[[8], pl.FP32]]):
                with pl.manual_scope():
                    launch = pl.submit(self.group, dst, attrs={"arg_directions": [pl.adir.output_existing]})
                    _payload = ()
                    done = launch[1]
                    _fence = pl.system.task_dummy(deps=[done])

        after = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(after, Expected)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.SignatureContractValid)
        passes.verify_properties(props, after, "DeriveCallDirections")
        _verify_call_directions(after)
        group = after["group"]
        assert group is not None and ir.returned_param_indices(group, after) == [0]

    def test_mutually_recursive_wrappers_reach_a_fixed_point(self):
        """A wrapper cycle must not lose a write dependency, whatever the visit order.

        ``a`` forwards ``p`` to an Out kernel *and* to wrapper ``z``; ``z`` calls
        back into ``a``. Wrappers are visited in program-map (name) order, so
        ``a`` is seeded first. A recursive walk with a cycle guard would memoize
        ``z`` from ``a``'s *declared* directions — before ``a`` itself is
        promoted — leaving ``z.p`` as ``In`` and dropping its write dependency.
        Iterating the monotone merge to a fixed point cannot.

        The cycle forces at least one call to reference a function declared later
        in the class, so ``Expected`` (like ``Before``) contains a forward
        reference — exercising the parser's attrs-preserving rebuild of an
        annotated assignment whose callee return type is not yet known.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.Group)
            def a(
                self,
                x: pl.Tensor[[64], pl.FP32],
                p: pl.Tensor[[64], pl.FP32],
            ) -> pl.Tensor[[64], pl.FP32]:
                _r0: pl.Tensor[[64], pl.FP32] = self.z(x, p)
                r1: pl.Tensor[[64], pl.FP32] = self.kern(x, p)
                return r1

            @pl.function(type=pl.FunctionType.InCore)
            def kern(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t: pl.Tile[[64], pl.FP32] = pl.load(x, [0], [64])
                r: pl.Tensor[[64], pl.FP32] = pl.store(t, [0], out)
                return r

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                d: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.a(x, d)
                return pl.assemble(destination, r, [0])

            @pl.function(type=pl.FunctionType.Group)
            def z(
                self,
                x: pl.Tensor[[64], pl.FP32],
                p: pl.Tensor[[64], pl.FP32],
            ) -> pl.Tensor[[64], pl.FP32]:
                r: pl.Tensor[[64], pl.FP32] = self.a(x, p)
                return r

        @pl.program
        class Expected:
            # `p` is written through the kernel, so it is Out on BOTH wrappers —
            # the fixed point. A recursive walk with a cycle guard would leave
            # `z.p` as In here.
            @pl.function(type=pl.FunctionType.Group, level=pl.Level.CORE_GROUP, role=pl.Role.SubWorker)
            def a(
                self,
                x: pl.Tensor[[64], pl.FP32],
                p: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                # `z` writes `p` first (OutputExisting); `kern` is then the second
                # writer-unit in the same scope, so R-prior promotes it to InOut.
                _r0: pl.Tensor[[64], pl.FP32] = self.z(
                    x, p, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]}
                )
                r1: pl.Tensor[[64], pl.FP32] = self.kern(
                    x, p, attrs={"arg_directions": [pl.adir.input, pl.adir.inout]}
                )
                return r1

            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kern(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64])
                r = pl.tile.store(t, [0], out)
                return r

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                d: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.a(x, d, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return pl.assemble(destination, r, [0])

            @pl.function(type=pl.FunctionType.Group, level=pl.Level.CORE_GROUP, role=pl.Role.SubWorker)
            def z(
                self,
                x: pl.Tensor[[64], pl.FP32],
                p: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.a(x, p, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return r

        After = passes.derive_call_directions()(Before)
        ir.assert_structural_equal(After, Expected)
        # A stale wrapper signature would make the pass fail its own verifier.
        _verify_call_directions(After)


class TestVerifyWrapperDirections:
    """The CallDirectionsResolved verifier rejects a wrapper left with stale directions."""

    def test_stale_group_directions_rejected(self):
        # `group` declares `out` as In, but its kernel call writes it and the
        # call sites already carry the matching arg_directions — exactly the
        # inconsistency Phase 0 exists to prevent.
        @pl.program
        class Stale:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64], target_memory=pl.Mem.Vec)
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function(type=pl.FunctionType.Group, level=pl.Level.CORE_GROUP, role=pl.Role.SubWorker)
            def group(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Tensor[[64], pl.FP32],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.kernel(x, out, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return r

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.group(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.input]})
                return r

        with pytest.raises(pypto.Error, match="stale param_directions_"):
            _verify_call_directions(Stale)

    def test_materialized_group_directions_accepted(self):
        @pl.program
        class Fresh:
            @pl.function(type=pl.FunctionType.InCore, level=pl.Level.CHIP_DIE, role=pl.Role.SubWorker)
            def kernel(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                t = pl.tile.load(x, [0], [64], [64], target_memory=pl.Mem.Vec)
                ret = pl.tile.store(t, [0], out)
                return ret

            @pl.function(type=pl.FunctionType.Group, level=pl.Level.CORE_GROUP, role=pl.Role.SubWorker)
            def group(
                self,
                x: pl.Tensor[[64], pl.FP32],
                out: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.kernel(x, out, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return r

            @pl.function
            def main(
                self,
                x: pl.Tensor[[64], pl.FP32],
                dst: pl.Tensor[[64], pl.FP32],
                destination: pl.Out[pl.Tensor[[64], pl.FP32]],
            ) -> pl.Tensor[[64], pl.FP32]:
                r = self.group(x, dst, attrs={"arg_directions": [pl.adir.input, pl.adir.output_existing]})
                return pl.assemble(destination, r, [0])

        _verify_call_directions(Fresh)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
