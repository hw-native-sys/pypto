# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Tests for author-declared allocations (``pl.Tile[..., pl.MemRef("name"), ...]``).

The one-argument ``pl.MemRef`` form is manual memory-reuse control: tiles bound
to the same declared allocation share it, and ``MemoryReuse`` never packs
anything else in. The point is to stop the packer from coalescing tiles whose
lifetimes merely happen not to overlap — coalescing them creates a false
dependency that serializes work that could otherwise overlap.

The feature spans three passes, so the tests are grouped by what they pin down:
  * ``TestBinding``      — InitMemRef derives size / space and shares the base
  * ``TestReuseControl`` — MemoryReuse leaves declared allocations alone
  * ``TestPipeline``     — the declaration survives the real pass pipeline
  * ``TestRejects``      — declarations the compiler must refuse
"""

import re
import textwrap

import pypto.language as pl
import pytest
from pypto import ir, passes
from pypto.backend import BackendType
from pypto.ir.pass_manager import OptimizationStrategy, PassManager
from pypto.language.parser.diagnostics import ParserTypeError

from .storage_test_utils import without_call_memrefs


def _tile_memrefs(program: ir.Program) -> dict[str, ir.MemRef]:
    """Map every TileType assignment's var name to its MemRef."""
    found: dict[str, ir.MemRef] = {}

    def walk(stmt):
        if stmt is None:
            return
        if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.var.type, ir.TileType):
            memref = stmt.var.type.memref
            if memref is not None:
                found[stmt.var.name_hint] = memref
        for attr in ("body", "then_body", "else_body", "stmts"):
            sub = getattr(stmt, attr, None)
            if sub is None:
                continue
            for child in sub if isinstance(sub, (list, tuple)) else [sub]:
                walk(child)

    for func in program.functions.values():
        walk(func.body)
    return found


def _base_names(program: ir.Program) -> dict[str, str]:
    """Map every TileType assignment's var name to its allocation's base name."""
    return {name: memref.base_.name_hint for name, memref in _tile_memrefs(program).items()}


def _const_offset(memref: ir.MemRef) -> int:
    """The MemRef's byte offset as an int, asserting it really is constant."""
    offset = memref.byte_offset_
    assert isinstance(offset, ir.ConstInt), f"expected a constant offset, got {type(offset).__name__}"
    return offset.value


def _tile_byte_ranges(program: ir.Program) -> list[tuple[str, str, int, int]]:
    """(tile name, base name, start, end) for every addressed on-chip tile MemRef.

    Read off the printed program because after AllocateMemoryAddr the address IS
    the MemRef's byte offset, and the printed form names the base it belongs to.
    """
    pattern = re.compile(r"(\w+): pl\.Tile\[.*?pl\.MemRef\((\w+), pl\.const\((\d+), pl\.INT64\), (\d+)\)")
    ranges = []
    for line in program.as_python().splitlines():
        m = pattern.search(line)
        if m:
            offset, size = int(m.group(3)), int(m.group(4))
            ranges.append((m.group(1), m.group(2), offset, offset + size))
    return ranges


def _alloc_lines(program: ir.Program) -> list[str]:
    """The on-chip allocation lines of the printed program."""
    return [line.strip() for line in program.as_python().splitlines() if ".alloc(pl.Mem." in line]


def _run_memory_pipeline(program: ir.Program) -> ir.Program:
    """init_mem_ref -> materialize_semantic_aliases -> memory_reuse, as in the real pipeline."""
    return passes.memory_reuse()(passes.materialize_semantic_aliases()(passes.init_mem_ref()(program)))


def _run_full_pipeline(program: ir.Program, last_pass: str) -> ir.Program:
    """Run the Default strategy up to and including ``last_pass``."""
    manager = PassManager(OptimizationStrategy.Default)
    names = manager.pass_names
    stop = names.index(last_pass)
    pipeline = passes.PassPipeline()
    for pass_obj in manager.passes[: stop + 1]:
        pipeline.add_pass(pass_obj)
    return pipeline.run(program)


def _allocated_branch(program: ir.Program) -> tuple[ir.IfStmt, list[ir.Stmt]]:
    func = _run_full_pipeline(program, "AllocateMemoryAddr").get_function("main")
    assert func is not None
    branch = next(stmt for stmt in ir.flatten_to_stmts(func.body) if isinstance(stmt, ir.IfStmt))
    assert branch.has_else()
    return branch, branch.else_body.stmts.stmts


def _tile_moves(stmts: list[ir.Stmt]) -> list[ir.AssignStmt]:
    return [
        stmt
        for stmt in stmts
        if isinstance(stmt, ir.AssignStmt)
        and isinstance(stmt.value, ir.Call)
        and stmt.value.op.name == ir.get_op("tile.move").name
    ]


def _branch_slice_program(
    windows: list[tuple[int, int, int]], swap: bool, *, nested: bool = False
) -> ir.Program:
    """Yield (width, then offset, else offset) slices, optionally through a three-way branch."""
    cols = max(max(then_col, else_col) + width for width, then_col, else_col in windows)
    groups = 2 if swap else 1
    slots = 3 if nested else 2
    count = groups * len(windows)
    names = ", ".join(f"r{i}" for i in range(count))
    lines = [
        "import pypto.language as pl",
        f'buf = pl.MemRef("buf", slots={slots})',
        "@pl.program",
        "class BranchSlices:",
        "    @pl.function(type=pl.FunctionType.InCore)",
        f"    def main(self, x: pl.Tensor[[{slots}, {cols}], pl.FP32], flag: pl.Scalar[pl.INT32],",
        f"             out: pl.Out[pl.Tensor[[{count}, {cols}], pl.FP32]])"
        f" -> pl.Tensor[[{count}, {cols}], pl.FP32]:",
    ]
    conditions = ("if flag > 0:", "if flag == 0:", "else:") if nested else ("if flag > 0:", "else:")
    inner_names = ", ".join(f"inner{i}" for i in range(count))
    for arm, condition in enumerate(conditions):
        if nested and arm == 1:
            lines.append("        else:")
        inner_arm = nested and arm > 0
        body = [f"        {condition}"]
        views = []
        for group in range(groups):
            slot = (arm + group) % slots
            root = f"tile_{arm}_{group}"
            body.append(
                f"            {root}: pl.Tile[[1, {cols}], pl.FP32, buf[{slot}], pl.Mem.Vec]"
                f" = pl.load(x, [{group}, 0], [1, {cols}])"
            )
            body.append(f"            {root}_alias = {root}")
            for i, (width, then_col, else_col) in enumerate(windows):
                offset = then_col if arm == 0 else else_col
                parent = f"{root}_alias" if i == 1 else root
                view = f"{root}_{i}"
                body.append(f"            {view} = pl.tile.slice({parent}, [1, {width}], [0, {offset}])")
                views.append(view)
        body.append(f"            {inner_names if inner_arm else names} = pl.yield_({', '.join(views)})")
        lines.extend("    " + line if inner_arm else line for line in body)
    if nested:
        lines.append(f"            {names} = pl.yield_({inner_names})")
    lines.extend(f"        out = pl.store(r{i}, [{i}, 0], out)" for i in range(count))
    lines.append("        return out")
    return pl.parse_program("\n".join(lines))


def _run_dsa_rp_pipeline(program: ir.Program) -> ir.Program:
    """Run the allocation passes with DSA-RP owning placement."""
    with passes.PassContext(
        [],
        memory_planner=passes.MemoryPlanner.DSA_RP,
    ):
        return passes.allocate_memory_addr()(
            passes.materialize_semantic_aliases()(passes.init_mem_ref()(program))
        )


class TestBinding:
    """InitMemRef honors the binding and derives what the author did not write."""

    def test_same_name_shares_one_allocation(self):
        """Two tiles naming one allocation end up on one base Ptr, so one alloc."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("scratch"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("scratch"), pl.Mem.Vec] = pl.exp(t0)
                return pl.store(t1, [0, 0], out)

        after = passes.init_mem_ref()(Before)
        bases = _base_names(after)
        assert bases["t0"] == "scratch"
        assert bases["t1"] == "scratch"
        assert len(_alloc_lines(after)) == 1

    def test_distinct_names_stay_distinct(self):
        """Different names are different allocations, even with disjoint lifetimes."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("pong"), pl.Mem.Vec] = pl.exp(t0)
                return pl.store(t1, [0, 0], out)

        after = passes.init_mem_ref()(Before)
        bases = _base_names(after)
        assert bases["t0"] == "ping"
        assert bases["t1"] == "pong"
        assert len(_alloc_lines(after)) == 2

    def test_declared_name_does_not_capture_a_same_named_variable(self):
        """A declared name is its own namespace, not a Python variable name.

        The base-Ptr interner falls back to a scope lookup so `pl.MemRef(base, ...)`
        can name an alloc-defined Ptr. A declaration has no such Ptr — it is
        resolved before InitMemRef makes one — so that fallback could only
        misfire: a name matching an in-scope variable would take that variable, of
        arbitrary type, as the allocation base, and the alloc would then declare a
        Tensor-typed var as a base Ptr.
        """
        source = """
import pypto.language as pl


@pl.program
class Collide:
    @pl.function
    def main(self, a: pl.Tensor[[64, 64], pl.FP32],
             out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("a"), pl.Mem.Vec] = pl.load(a, [0, 0], [64, 64])
        return pl.store(t0, [0, 0], out)
"""
        after = passes.init_mem_ref()(pl.parse_program(source))
        base = _tile_memrefs(after)["t0"].base_
        assert isinstance(base.type, ir.PtrType), f"declared base must be a Ptr, got {base.type}"
        allocs = _alloc_lines(after)
        assert len(allocs) == 1 and "pinned=True" in allocs[0], allocs
        assert "pl.Ptr = pl.tile.alloc" in allocs[0], f"alloc must bind a Ptr, got {allocs[0]}"

    def test_declared_allocation_is_referenced_by_variable(self):
        """The preferred form: declare once, reference by variable.

        A misspelled reference is a Python ``NameError`` rather than a silently
        distinct allocation, which is what the inline string form cannot give. An
        unnamed declaration takes the name of the variable it is bound to, so the
        name is written once.
        """
        ping = pl.MemRef()
        pong = pl.MemRef()

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, ping, pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pong, pl.Mem.Vec] = pl.exp(t0)
                t2: pl.Tile[[64, 64], pl.FP32, ping, pl.Mem.Vec] = pl.exp(t1)
                return pl.store(t2, [0, 0], out)

        after = passes.init_mem_ref()(Before)
        bases = _base_names(after)
        assert bases["t0"] == bases["t2"] == "ping"
        assert bases["t1"] == "pong"
        assert len(_alloc_lines(after)) == 2

    def test_declared_allocation_keeps_its_declared_name(self):
        """An explicit name overrides the variable the declaration is bound to."""
        slot = pl.MemRef("l0c_ping")

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, slot, pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                return pl.store(t0, [0, 0], out)

        assert _base_names(passes.init_mem_ref()(Before))["t0"] == "l0c_ping"

    def test_declaration_is_an_explicit_flag_not_a_zero_size(self):
        """A zero-sized ordinary MemRef is a compiler allocation, not a binding.

        The declaration is carried by ``MemRef.is_pinned_``. Inferring it from
        ``size_ == 0`` instead would make the classification depend on a value
        the size field is merely unlikely to hold, rather than on what the IR
        actually says.
        """
        source = """
import pypto.language as pl


@pl.program
class Zero:
    @pl.function
    def main(self, a: pl.Tensor[[64, 64], pl.FP32],
             out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("mybuf", 0, 0), pl.Mem.Vec] = pl.load(a, [0, 0], [64, 64])
        return pl.store(t0, [0, 0], out)
"""
        parsed = pl.parse_program(source)
        memref = _tile_memrefs(parsed)["t0"]
        assert memref.size_ == 0 and not memref.is_pinned_
        assert "pinned=True" not in passes.init_mem_ref()(parsed).as_python()

    def test_unresolved_declaration_prints_one_arg_and_round_trips(self):
        """The printed form of a declaration is the form the author wrote.

        A declaration carries no size or address to print — InitMemRef derives
        both — so printing the three-argument form would have to invent them, and
        would lose the distinction on reparse.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("scratch"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                return pl.store(t0, [0, 0], out)

        dumped = Before.as_python()
        assert 'pl.MemRef("scratch")' in dumped, dumped
        ir.assert_structural_equal(Before, pl.parse_program(dumped))
        # Resolution consumes the binding: the pinned alloc carries it from here on.
        assert not any(mr.is_pinned_ for mr in _tile_memrefs(passes.init_mem_ref()(Before)).values())

    def test_binds_a_transpose_output(self):
        """`tile.transpose` owns its output allocation, so it may be bound.

        It inherits the input's memory *space*, but `pto.ttrans` is registered
        `not_inplace_safe()` — the permute lands in a fresh buffer. Treating
        space inheritance as allocation inheritance would refuse a binding the
        hardware has no problem with.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 32], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 64], pl.FP32]],
            ) -> pl.Tensor[[32, 64], pl.FP32]:
                t0: pl.Tile[[64, 32], pl.FP32, pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 32], target_memory=pl.Mem.Vec
                )
                tr: pl.Tile[[32, 64], pl.FP32, pl.MemRef("trans"), pl.Mem.Vec] = pl.tile.transpose(t0, 0, 1)
                return pl.store(tr, [0, 0], out)

        after = passes.init_mem_ref()(Before)
        assert _base_names(after)["tr"] == "trans"

    def test_size_is_the_largest_bound_tile(self):
        """The author writes no byte count: it is sized to hold any member."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out_big: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                out_small: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[32, 32], pl.FP32]]:
                big: pl.Tile[[64, 64], pl.FP32, pl.MemRef("scratch"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                r_big: pl.Tensor[[64, 64], pl.FP32] = pl.store(big, [0, 0], out_big)
                # `big` is dead by now, so `small` may legally take over the allocation.
                small: pl.Tile[[32, 32], pl.FP32, pl.MemRef("scratch"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [32, 32], target_memory=pl.Mem.Vec
                )
                r_small: pl.Tensor[[32, 32], pl.FP32] = pl.store(small, [0, 0], out_small)
                return r_big, r_small

        after = passes.init_mem_ref()(Before)
        memrefs = _tile_memrefs(after)
        # 64*64*4 == 16384 dominates 32*32*4 == 4096; both members see that size.
        assert memrefs["big"].size_ == 16384
        assert memrefs["small"].size_ == 16384

    def test_allocation_is_marked_pinned(self):
        """The alloc carries `pinned=True` so later passes can tell it apart."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("scratch"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                return pl.store(t0, [0, 0], out)

        after = passes.init_mem_ref()(Before)
        allocs = _alloc_lines(after)
        assert len(allocs) == 1
        assert "pinned=True" in allocs[0]

    def test_pinned_allocation_round_trips(self):
        """The printed `pinned=True` form re-parses to a structurally equal program."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("scratch"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                return pl.store(t0, [0, 0], out)

        after = passes.init_mem_ref()(Before)
        reparsed = pl.parse_program(after.as_python())
        ir.assert_structural_equal(after, reparsed)


class TestInheritedBinding:
    """An in-place result may carry its source's declaration without rebinding it."""

    @staticmethod
    def _initialize(program: ir.Program, through_pipeline: bool) -> ir.Program:
        # Full lowering exercises both SSA and later type re-deduction; neither
        # may replace an explicit output constraint with the input's binding.
        if through_pipeline:
            return _run_full_pipeline(program, "InitMemRef")
        return passes.init_mem_ref()(program)

    def test_gather_inherits_seed_binding(self):
        """Type deduction copies the binding even without a loop or result annotation."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, x: pl.Tensor[[8, 32], pl.BF16]) -> pl.Tile[[8, 32], pl.BF16]:
                seed: pl.Tile[[8, 32], pl.BF16, pl.MemRef("stage"), pl.Mem.Vec] = pl.tile.full(
                    [8, 32], dtype=pl.BF16, value=0.0
                )
                result = pl.gather_row(seed, x, [0, 0], [0, 0], [1, 32])
                return result

        after = _run_memory_pipeline(Before)
        refs = _tile_memrefs(after)
        assert refs["result"] is refs["seed"]
        assert refs["result"].base_.name_hint == "stage"
        assert refs["result"].size_ == 512
        assert _alloc_lines(after) == ["stage: pl.Ptr = pl.tile.alloc(pl.Mem.Vec, 512, pinned=True)"]

    def test_gather_loop_preserves_binding(self, ascend_backend, tmp_path):
        """Issue #3439: only the owning seed is annotated, including through SSA."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self, x: pl.Tensor[[8, 32], pl.BF16], out: pl.Out[pl.Tensor[[8, 32], pl.BF16]]
            ) -> pl.Tensor[[8, 32], pl.BF16]:
                seed: pl.Tile[[8, 32], pl.BF16, pl.MemRef("stage"), pl.Mem.Vec] = pl.tile.full(
                    [8, 32], dtype=pl.BF16, value=0.0
                )
                result = seed
                for row in pl.range(8):
                    result = pl.gather_row(result, x, [row, 0], [row, 0], [1, 32])
                return pl.store(result, [0, 0], out)

            @pl.function(type=pl.FunctionType.Orchestration)
            def main(
                self, x: pl.Tensor[[8, 32], pl.BF16], out: pl.Out[pl.Tensor[[8, 32], pl.BF16]]
            ) -> pl.Tensor[[8, 32], pl.BF16]:
                return self.kernel(x, out)

        after = _run_full_pipeline(Before, "AllocateMemoryAddr")
        refs = list(_tile_memrefs(after).values())
        assert len(refs) >= 3  # seed, its alias, and the gather definition
        assert all(ref.base_ is refs[0].base_ and _const_offset(ref) == 0 for ref in refs)
        assert refs[0].base_.name_hint == "stage"
        assert len(_alloc_lines(after)) == 1
        assert "pinned=True" in _alloc_lines(after)[0]
        # Exercise codegen as well; assembly and device execution are unnecessary
        # for checking the storage contract and require a separate PTOAS install.
        ir.compile(Before, output_dir=str(tmp_path), backend_type=ascend_backend, skip_ptoas=True)
        assert list(tmp_path.rglob("*.pto"))

    @pytest.mark.parametrize("through_pipeline", [False, True])
    @pytest.mark.parametrize("result_slot", [0, 1])
    def test_explicit_gather_binding(self, result_slot, through_pipeline, ascend_backend):
        """Compatible annotations are legal, but a different slot is not."""
        stage = pl.MemRef("stage", slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, x: pl.Tensor[[8, 32], pl.BF16], out: pl.Out[pl.Tensor[[8, 32], pl.BF16]]
            ) -> pl.Tensor[[8, 32], pl.BF16]:
                seed: pl.Tile[[8, 32], pl.BF16, stage[1], pl.Mem.Vec] = pl.tile.full(
                    [8, 32], dtype=pl.BF16, value=0.0
                )
                result: pl.Tile[[8, 32], pl.BF16, stage[result_slot], pl.Mem.Vec] = pl.gather_row(
                    seed, x, [0, 0], [0, 0], [1, 32]
                )
                return pl.store(result, [0, 0], out)

        if result_slot != 1:
            with pytest.raises(ValueError, match="lands in its source tile's allocation"):
                self._initialize(Before, through_pipeline)
            return
        after = self._initialize(Before, through_pipeline)
        refs = list(_tile_memrefs(after).values())
        assert len(refs) == 2
        assert refs[0] is refs[1]
        assert _const_offset(refs[1]) == 512
        assert refs[1].slot_count_ == 2

    @pytest.mark.parametrize("through_pipeline", [False, True])
    def test_rejects_gather_binding_to_other_allocation(self, through_pipeline, ascend_backend):
        """An inferred result binding must not hide a conflicting annotation."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self, x: pl.Tensor[[8, 32], pl.BF16], out: pl.Out[pl.Tensor[[8, 32], pl.BF16]]
            ) -> pl.Tensor[[8, 32], pl.BF16]:
                seed: pl.Tile[[8, 32], pl.BF16, pl.MemRef("stage"), pl.Mem.Vec] = pl.tile.full(
                    [8, 32], dtype=pl.BF16, value=0.0
                )
                result: pl.Tile[[8, 32], pl.BF16, pl.MemRef("elsewhere"), pl.Mem.Vec] = pl.gather_row(
                    seed, x, [0, 0], [0, 0], [1, 32]
                )
                return pl.store(result, [0, 0], out)

        with pytest.raises(ValueError, match="lands in its source tile's allocation"):
            self._initialize(Before, through_pipeline)

    @pytest.mark.parametrize(
        "replacement",
        [
            "second",
            "pl.gather_row(second, x, [1, 0], [1, 0], [1, 32])",
            "pl.reshape(second, [8, 32])",
            "pl.tile.slice(second, [8, 32], [0, 0])",
        ],
    )
    @pytest.mark.parametrize("binding", [None, "first", "second"])
    def test_reassignment_follows_new_source(self, ascend_backend, replacement, binding):
        """Only an explicit annotation may constrain the new definition's binding."""
        annotation = f': pl.Tile[[8, 32], pl.BF16, pl.MemRef("{binding}"), pl.Mem.Vec]' if binding else ""

        before = pl.parse(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(
        self, x: pl.Tensor[[8, 32], pl.BF16], out: pl.Out[pl.Tensor[[8, 32], pl.BF16]]
    ) -> pl.Tensor[[8, 32], pl.BF16]:
        first: pl.Tile[[8, 32], pl.BF16, pl.MemRef("first"), pl.Mem.Vec] = pl.tile.full(
            [8, 32], dtype=pl.BF16, value=0.0
        )
        second: pl.Tile[[8, 32], pl.BF16, pl.MemRef("second"), pl.Mem.Vec] = pl.tile.full(
            [8, 32], dtype=pl.BF16, value=0.0
        )
        result = pl.gather_row(first, x, [0, 0], [0, 0], [1, 32])
        pl.store(result, [0, 0], out)
        result{annotation} = {replacement}
        return pl.store(result, [0, 0], out)
""")
        assert isinstance(before, ir.Program)
        if binding == "first":
            with pytest.raises(ValueError, match="lands in its source tile's allocation"):
                _run_full_pipeline(before, "InitMemRef")
            return
        after = _run_full_pipeline(before, "InitMemRef")
        bases = [
            ref.base_.name_hint for name, ref in _tile_memrefs(after).items() if name.startswith("result")
        ]
        assert bases == ["first", "second"]

    @pytest.mark.parametrize("binding", ["source", "other"])
    def test_plain_alias_definition_keeps_explicit_binding(self, ascend_backend, binding):
        """A fresh alias's explicit constraint must also survive inlining and SSA."""
        before = pl.parse(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, out: pl.Out[pl.Tensor[[8, 32], pl.BF16]]) -> pl.Tensor[[8, 32], pl.BF16]:
        source: pl.Tile[[8, 32], pl.BF16, pl.MemRef("source"), pl.Mem.Vec] = pl.tile.full(
            [8, 32], dtype=pl.BF16, value=0.0
        )
        result: pl.Tile[[8, 32], pl.BF16, pl.MemRef("{binding}"), pl.Mem.Vec] = source
        return pl.store(result, [0, 0], out)
""")
        assert isinstance(before, ir.Program)
        if binding == "other":
            with pytest.raises(ValueError, match="lands in its source tile's allocation"):
                _run_full_pipeline(before, "InitMemRef")
            return
        refs = _tile_memrefs(_run_full_pipeline(before, "InitMemRef"))
        # Canonicalization may eliminate this single-use alias entirely.
        assert {ref.base_.name_hint for ref in refs.values()} == {"source"}

    @pytest.mark.parametrize("initial", ["first", "pl.gather_row(first, x, [0, 0], [0, 0], [1, 32])"])
    @pytest.mark.parametrize("through_inline", [False, True])
    def test_fresh_alias_follows_reassigned_source(self, ascend_backend, initial, through_inline):
        """An inferred LHS binding must not constrain an alias of a mutable Var."""
        helper = (
            """
    @pl.function(type=pl.FunctionType.Inline)
    def helper(self, value: pl.Tile[[8, 32], pl.BF16, pl.Mem.Vec]):
        return value
"""
            if through_inline
            else ""
        )
        inline_call = "self.helper(first)" if through_inline else ""
        before = pl.parse(f"""
@pl.program
class Before:
{helper}
    @pl.function(type=pl.FunctionType.InCore)
    def main(
        self, x: pl.Tensor[[8, 32], pl.BF16], out: pl.Out[pl.Tensor[[8, 32], pl.BF16]]
    ) -> pl.Tensor[[8, 32], pl.BF16]:
        first: pl.Tile[[8, 32], pl.BF16, pl.MemRef("first"), pl.Mem.Vec] = pl.tile.full(
            [8, 32], dtype=pl.BF16, value=0.0
        )
        second: pl.Tile[[8, 32], pl.BF16, pl.MemRef("second"), pl.Mem.Vec] = pl.tile.full(
            [8, 32], dtype=pl.BF16, value=1.0
        )
        {inline_call}
        current = {initial}
        pl.store(current, [0, 0], out)
        current = second
        alias = current
        return pl.store(alias, [0, 0], out)
""")
        assert isinstance(before, ir.Program)
        after = _run_full_pipeline(before, "InitMemRef")
        stored_bases = []

        class StoreVisitor(ir.IRVisitor):
            def visit_call(self, op: ir.Call) -> None:
                if op.op.name == ir.get_op("tile.store").name:
                    tile_type = op.args[0].type
                    assert isinstance(tile_type, ir.TileType)
                    assert tile_type.memref is not None
                    stored_bases.append(tile_type.memref.base_.name_hint)
                super().visit_call(op)

        StoreVisitor().visit_program(after)
        assert stored_bases == ["first", "second"]

    def test_plain_alias_reassignment_to_unbound_source(self, ascend_backend):
        """A plain alias can leave a pinned source for a compiler-managed tile."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self, out: pl.Out[pl.Tensor[[8, 32], pl.BF16]]) -> pl.Tensor[[8, 32], pl.BF16]:
                first: pl.Tile[[8, 32], pl.BF16, pl.MemRef("first"), pl.Mem.Vec] = pl.tile.full(
                    [8, 32], dtype=pl.BF16, value=0.0
                )
                second = pl.tile.full([8, 32], dtype=pl.BF16, value=1.0)
                result = first
                pl.store(result, [0, 0], out)
                result = second
                return pl.store(result, [0, 0], out)

        refs = _tile_memrefs(_run_full_pipeline(Before, "InitMemRef"))
        results = [ref for name, ref in refs.items() if name.startswith("result")]
        assert len(results) == 2
        assert results[0].base_.name_hint == "first"
        second = next(ref for name, ref in refs.items() if name.startswith("second"))
        assert results[1] is second
        assert results[1].base_ is not results[0].base_

    @pytest.mark.parametrize("different_slot", [False, True])
    def test_runtime_slot_gather_binding(self, different_slot):
        """Equal symbolic indices need structural comparison, not pointer equality."""
        result_index = "(i + 1) % 2" if different_slot else "i % 2"
        source = f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, x: pl.Tensor[[8, 32], pl.BF16], out: pl.Out[pl.Tensor[[8, 32], pl.BF16]]):
        for i in pl.range(8):
            seed: pl.Tile[[8, 32], pl.BF16, pl.MemRef("stage", slots=2)[i % 2], pl.Mem.Vec] = pl.tile.full(
                [8, 32], dtype=pl.BF16, value=0.0
            )
            result: pl.Tile[[8, 32], pl.BF16, pl.MemRef("stage", slots=2)[{result_index}], pl.Mem.Vec] = (
                pl.gather_row(seed, x, [0, 0], [0, 0], [1, 32])
            )
            pl.store(result, [0, 0], out)
"""
        before = pl.parse(source)
        assert isinstance(before, ir.Program)
        if different_slot:
            with pytest.raises(ValueError, match="lands in its source tile's allocation"):
                passes.init_mem_ref()(before)
            return
        refs = _tile_memrefs(passes.init_mem_ref()(before))
        assert refs["result"] is refs["seed"]
        assert not isinstance(refs["result"].byte_offset_, ir.ConstInt)

    def test_matching_reshape_binding(self):
        """A full view may restate its source's binding without owning a new buffer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self) -> pl.Tile[[4, 64], pl.BF16]:
                seed: pl.Tile[[8, 32], pl.BF16, pl.MemRef("stage"), pl.Mem.Vec] = pl.tile.full(
                    [8, 32], dtype=pl.BF16, value=0.0
                )
                result: pl.Tile[[4, 64], pl.BF16, pl.MemRef("stage"), pl.Mem.Vec] = pl.reshape(seed, [4, 64])
                return result

        refs = _tile_memrefs(passes.init_mem_ref()(Before))
        assert refs["result"] is refs["seed"]

    def test_rejects_slice_binding_at_wrong_offset(self):
        """A view's base may match while its derived address differs from slot zero."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(self) -> pl.Tile[[4, 32], pl.BF16]:
                seed: pl.Tile[[8, 32], pl.BF16, pl.MemRef("stage"), pl.Mem.Vec] = pl.tile.full(
                    [8, 32], dtype=pl.BF16, value=0.0
                )
                result: pl.Tile[[4, 32], pl.BF16, pl.MemRef("stage"), pl.Mem.Vec] = pl.tile.slice(
                    seed, [4, 32], [4, 0]
                )
                return result

        with pytest.raises(ValueError, match="lands in its source tile's allocation"):
            passes.init_mem_ref()(Before)


class TestSlots:
    """A declaration may hold N equally-sized slots, selected by subscript.

    The point is a ping-pong the packer cannot collapse: the slots are one
    allocation, so they are contiguous and uniformly sized, and the index may be
    a runtime value so a rotation needs no unrolling.
    """

    @pytest.mark.parametrize("run_simplify", [False, True])
    def test_nested_constant_slot_index_has_a_static_address(self, run_simplify):
        """A named constant slot has the same address and metadata as a literal slot."""
        buffers = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                for _iteration in pl.range(2):
                    base: pl.Scalar[pl.INDEX] = 2
                    slot: pl.Scalar[pl.INDEX] = base - 1
                    selected: pl.Tile[[16, 16], pl.FP32, buffers[slot], pl.Mem.Vec] = pl.load(
                        a, [0, 0], [16, 16], target_memory=pl.Mem.Vec
                    )
                    _result = pl.store(selected, [0, 0], out)
                return out

        prepared = passes.convert_to_ssa()(Before)
        if run_simplify:
            prepared = passes.simplify()(prepared)
        after = passes.init_mem_ref()(prepared)
        selected = [memref for name, memref in _tile_memrefs(after).items() if name.startswith("selected")]
        assert len(selected) == 1
        assert _const_offset(selected[0]) == 16 * 16 * 4
        assert isinstance(selected[0].slot_index_, ir.ConstInt)
        assert selected[0].slot_index_.value == 1
        assert selected[0].slot_count_ == 2

    def test_simplify_preserves_a_runtime_slot_index(self):
        """A rotating slot keeps its runtime index in both metadata and address."""
        buffers = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                for iteration in pl.range(2):
                    slot: pl.Scalar[pl.INDEX] = iteration % 2
                    selected: pl.Tile[[16, 16], pl.FP32, buffers[slot], pl.Mem.Vec] = pl.load(
                        a, [0, 0], [16, 16], target_memory=pl.Mem.Vec
                    )
                    _result = pl.store(selected, [0, 0], out)
                return out

        simplified = passes.simplify()(passes.convert_to_ssa()(Before))
        after = passes.init_mem_ref()(simplified)
        selected = [memref for name, memref in _tile_memrefs(after).items() if name.startswith("selected")]
        assert len(selected) == 1
        assert selected[0].slot_index_ is not None
        assert not isinstance(selected[0].slot_index_, ir.ConstInt)
        assert not isinstance(selected[0].byte_offset_, ir.ConstInt)
        assert selected[0].slot_count_ == 2

    def test_slots_are_one_allocation_at_distinct_offsets(self):
        """N slots become one allocation of N x slot, addressed by offset."""
        l0c = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, l0c[0], pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, l0c[1], pl.Mem.Vec] = pl.exp(t0)
                return pl.store(t1, [0, 0], out)

        after = passes.init_mem_ref()(Before)
        memrefs = _tile_memrefs(after)
        slot_size = 64 * 64 * 4
        # One allocation, reserving both slots; the slots differ only by offset.
        assert len(_alloc_lines(after)) == 1
        assert f"{2 * slot_size}" in _alloc_lines(after)[0]
        assert memrefs["t0"].base_ is memrefs["t1"].base_
        assert _const_offset(memrefs["t0"]) == 0
        assert _const_offset(memrefs["t1"]) == slot_size
        # Each MemRef spans its OWN slot, so [offset, offset + size_) stays inside
        # the allocation and the two slots do not overlap for MayAlias.
        assert memrefs["t0"].size_ == memrefs["t1"].size_ == slot_size

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_branches_use_the_same_two_slots_in_reverse_order(self, planner, tmp_path):
        buf = pl.MemRef("buf", slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[2, 64], pl.FP32],
                flag: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                if flag > 0:
                    a: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [0, 0], [1, 64])
                    t: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                    pl.store(a, [1, 0], out)
                    chosen = pl.yield_(t)
                else:
                    b: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                    u: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [0, 0], [1, 64])
                    pl.store(b, [1, 0], out)
                    chosen = pl.yield_(u)
                return pl.store(chosen, [0, 0], out)

        with passes.PassContext([], memory_planner=planner):
            ir.compile(Before, backend_type=BackendType.Ascend950, output_dir=str(tmp_path), skip_ptoas=True)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_reuse_after_nested_branch_waits_for_joined_tile(self, planner, tmp_path):
        buf = pl.MemRef("buf", slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[2, 64], pl.FP32],
                flag: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                if flag > 0:
                    if flag > 1:
                        keep: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [0, 0], [1, 64])
                        inner = pl.yield_(keep)
                    else:
                        tmp: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                        inner = pl.yield_(tmp)
                    chosen = pl.yield_(inner)
                else:
                    sibling: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                    other: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(x, [0, 0], [1, 64])
                    pl.store(sibling, [1, 0], out)
                    chosen = pl.yield_(other)
                overwrite: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                out = pl.store(overwrite, [1, 0], out)
                return pl.store(chosen, [0, 0], out)

        # Both planners must identify the write after the join. DSA-RP can report
        # the copy into the result slot as the tile that write would clobber.
        with pytest.raises(ValueError, match="and 'overwrite[^']*'.*live at the same time"):
            with passes.PassContext([], memory_planner=planner):
                ir.compile(
                    Before, backend_type=BackendType.Ascend950, output_dir=str(tmp_path), skip_ptoas=True
                )

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_two_yielded_tiles_can_swap_declared_slots(self, planner, ascend_backend):
        buf = pl.MemRef("buf", slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[4, 64], pl.FP32],
                flag: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[3, 64], pl.FP32]],
            ) -> pl.Tensor[[3, 64], pl.FP32]:
                if flag > 0:
                    a: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [0, 0], [1, 64])
                    b: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                    first, second, repeated = pl.yield_(a, b, a)
                else:
                    c: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(x, [2, 0], [1, 64])
                    d: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [3, 0], [1, 64])
                    first, second, repeated = pl.yield_(c, d, c)
                out = pl.store(first, [0, 0], out)
                out = pl.store(second, [1, 0], out)
                return pl.store(repeated, [2, 0], out)

        with passes.PassContext([], memory_planner=planner):
            branch, stmts = _allocated_branch(Before)

        def address(var):
            return _const_offset(var.type.memref)

        # Replay writes at their allocated byte addresses. Two sequential moves
        # around a swap lose the second source, even though the program compiles.
        contents = {}
        for stmt in stmts:
            if isinstance(stmt, ir.AssignStmt) and isinstance(stmt.value, ir.Call):
                if stmt.value.op.name == ir.get_op("tile.load").name:
                    offsets = stmt.value.args[1]
                    assert isinstance(offsets, ir.MakeTuple) and isinstance(offsets.elements[0], ir.ConstInt)
                    contents[address(stmt.var)] = offsets.elements[0].value
                elif stmt.value.op.name == ir.get_op("tile.move").name:
                    contents[address(stmt.var)] = contents[address(stmt.value.args[0])]
        assert [contents[address(var)] for var in branch.return_vars] == [2, 3, 2]

    @pytest.mark.parametrize(
        ("view_cols", "col", "planner"),
        [(64, 0, passes.MemoryPlanner.PYPTO), (32, 16, passes.MemoryPlanner.DSA_RP)],
        ids=["same-window", "shifted-view"],
    )
    def test_branch_transfer_preserves_each_yielded_view(self, view_cols, col, planner, ascend_backend):
        buf = pl.MemRef("buf", slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[2, 64], pl.FP32],
                flag: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[3, 64], pl.FP32]],
            ) -> pl.Tensor[[3, 64], pl.FP32]:
                if flag > 0:
                    a: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(
                        x, [0, 0], [1, 64], valid_shape=[1, 48]
                    )
                    av = pl.tile.slice(a, [1, view_cols], [0, col], valid_shape=[1, 32])
                    av_alias = av
                    small, full, again = pl.yield_(av, a, av_alias)
                else:
                    b: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(
                        x, [1, 0], [1, 64], valid_shape=[1, 48]
                    )
                    bv = pl.tile.slice(b, [1, view_cols], [0, col], valid_shape=[1, 32])
                    bv_alias = bv
                    bv_again = bv_alias
                    small, full, again = pl.yield_(bv_again, b, bv)
                out = pl.store(small, [0, 0], out)
                out = pl.store(full, [1, 0], out)
                return pl.store(again, [2, 0], out)

        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            branch, stmts = _allocated_branch(Before)
        (move,) = _tile_moves(stmts)

        def descriptor(var: ir.Expr) -> tuple[int, int]:
            tile = var.type
            assert isinstance(tile, ir.TileType) and tile.memref is not None
            view = tile.tile_view
            shape = view.valid_shape if view and view.valid_shape else tile.shape
            cols = shape[-1]
            assert isinstance(cols, ir.ConstInt)
            return cols.value, _const_offset(tile.memref)

        assert isinstance(move.value, ir.Call)
        read_cols, src = descriptor(move.value.args[0])
        write_cols, dst = descriptor(move.var)
        assert read_cols == write_cols == 48 and src != dst
        values = branch.else_body.yield_values
        slice_dst = dst + col * 4
        assert [descriptor(var) for var in values] == [
            (32, slice_dst),
            (48, dst),
            (32, slice_dst),
        ]

    @pytest.mark.parametrize(
        ("outer_col", "planner"),
        [
            (16, passes.MemoryPlanner.PYPTO),
            (16, passes.MemoryPlanner.DSA_RP),
            (0, passes.MemoryPlanner.PYPTO),
        ],
        ids=["pypto", "dsa-rp", "conflicting"],
    )
    def test_nested_branch_returns_tile_and_slice(self, outer_col, planner, ascend_backend):
        buf = pl.MemRef("buf", slots=3)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                x: pl.Tensor[[3, 64], pl.FP32],
                mode: pl.Scalar[pl.INT32],
                out: pl.Out[pl.Tensor[[2, 64], pl.FP32]],
            ) -> pl.Tensor[[2, 64], pl.FP32]:
                if mode == 0:
                    t: pl.Tile[[1, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(x, [0, 0], [1, 64])
                    s = pl.tile.slice(t, [1, 32], [0, outer_col])
                elif mode == 1:
                    t: pl.Tile[[1, 64], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(x, [1, 0], [1, 64])
                    s = pl.tile.slice(t, [1, 32], [0, 16])
                else:
                    t: pl.Tile[[1, 64], pl.FP32, buf[2], pl.Mem.Vec] = pl.load(x, [2, 0], [1, 64])
                    s = pl.tile.slice(t, [1, 32], [0, 16])
                out = pl.store(t, [0, 0], out)
                return pl.store(s, [1, 0], out)

        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            if outer_col != 16:
                with pytest.raises(ValueError, match="require overlapping destination slots"):
                    _allocated_branch(Before)
                return
            branch, stmts = _allocated_branch(Before)

        def windows(body):
            copies = []
            for move in _tile_moves(body):
                assert isinstance(move.value, ir.Call) and isinstance(move.var.type, ir.TileType)
                src = move.value.args[0].type
                dst = move.var.type.memref
                assert isinstance(src, ir.TileType) and src.memref is not None and dst is not None
                copies.append((_const_offset(src.memref), _const_offset(dst), dst.size_))
            return sorted(copies)

        inner = next(stmt for stmt in stmts if isinstance(stmt, ir.IfStmt))
        assert inner.has_else()
        # Each join copies the full tile once and reconstructs the slice 64 bytes into it.
        assert windows(inner.else_body.stmts.stmts) == [(512, 256, 256)]
        assert windows(stmts) == [(256, 0, 256)]
        values = branch.else_body.yield_values
        yielded_windows = []
        for var in values:
            tile = var.type
            assert isinstance(tile, ir.TileType) and tile.memref is not None
            yielded_windows.append((_const_offset(tile.memref), tile.memref.size_))
        assert sorted(yielded_windows) == [(0, 256), (64, 128)]

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_nested_branch_returns_only_sibling_slices(self, planner, ascend_backend):
        program = _branch_slice_program([(16, 16, 16), (32, 16, 16)], swap=False, nested=True)
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=False):
            branch, outer = _allocated_branch(program)
        inner = next(stmt for stmt in outer if isinstance(stmt, ir.IfStmt))
        assert inner.has_else()
        for region in (inner.else_body, branch.else_body):
            arm = region.stmts.stmts
            (move,) = _tile_moves(arm)
            tile = move.var.type
            assert isinstance(tile, ir.TileType) and tile.memref is not None and tile.memref.size_ == 128
            values = region.yield_values
            windows = []
            for var in values:
                view = var.type
                assert isinstance(view, ir.TileType) and view.memref is not None
                windows.append((_const_offset(view.memref), view.memref.size_))
            dst = _const_offset(tile.memref)
            assert windows == [(dst, 64), (dst, 128)]

    @pytest.mark.parametrize(
        ("windows", "moved_indices", "swap", "nested_planner"),
        [
            pytest.param([(256, i * 8, i * 8) for i in range(16)], range(16), True, None, id="dense-swap"),
            # A longer, earlier range must not hide the two siblings that can share a transfer.
            pytest.param(
                [(96, 8, 8), (16, 24, 24), (32, 24, 24)], (0, 2), False, None, id="same-origin-siblings"
            ),
            # The last slice misses its immediate predecessor but conflicts with the first one.
            pytest.param([(128, 0, 0), (8, 8, 8), (16, 48, 64)], None, False, None, id="hidden-conflict"),
            pytest.param(
                [(32, 0, 0), (32, 16, 16)], (0, 1), False, passes.MemoryPlanner.PYPTO, id="nested-shift"
            ),
            pytest.param(
                [(32, 0, 8), (32, 16, 24)], (0, 1), False, passes.MemoryPlanner.DSA_RP, id="nested-translated"
            ),
            pytest.param(
                [(32, 0, 0), (32, 16, 8)], None, False, passes.MemoryPlanner.PYPTO, id="nested-conflict"
            ),
        ],
    )
    def test_shifted_branch_slice_overlaps(
        self, windows, moved_indices, swap, nested_planner, ascend_backend
    ):
        program = _branch_slice_program(windows, swap, nested=nested_planner is not None)
        with passes.PassContext(
            [], memory_planner=nested_planner or passes.MemoryPlanner.PYPTO, enable_buffer_ir=False
        ):
            if moved_indices is None:
                with pytest.raises(ValueError, match="require overlapping destination slots"):
                    _allocated_branch(program)
                return
            branch, stmts = _allocated_branch(program)

        def window(var):
            memref = var.type.memref
            return _const_offset(memref), memref.size_

        def load_addresses(body):
            return [
                window(s.var)[0]
                for s in body
                if isinstance(s, ir.AssignStmt)
                and isinstance(s.value, ir.Call)
                and s.value.op.name == ir.get_op("tile.load").name
            ]

        dst = load_addresses(branch.then_body.stmts.stmts)
        # An inner join places its results in its then arm's slots.
        inner = next((stmt for stmt in stmts if isinstance(stmt, ir.IfStmt)), None)
        src = load_addresses(inner.then_body.stmts.stmts if inner is not None else stmts)
        targets = [(base + col * 4, width * 4) for base in dst for width, col, _ in windows]
        moves = _tile_moves(stmts)
        writes = [window(move.var) for move in moves]
        expected = [(base + windows[i][1] * 4, windows[i][0] * 4) for base in dst for i in moved_indices]
        # A dense swap saves one backing tile before writing either group of shifted slices.
        destination_writes = writes
        if swap:
            snapshot, *destination_writes = writes
            assert snapshot[1] == max(col + width for width, _, col in windows) * 4
        assert sorted(destination_writes) == sorted(expected)
        assert [window(var) for var in branch.else_body.yield_values] == targets
        assert [window(var) for var in branch.return_vars] == targets

        # Give every FP32 word a distinct value and replay the actual reads and writes.
        last_write = max((start + size) // 4 for start, size in writes)
        last_read = max(src) // 4 + max(col + width for width, _, col in windows)
        memory = list(range(max(last_write, last_read)))
        for move in moves:
            assert isinstance(move.value, ir.Call)
            read, size = window(move.value.args[0])
            write, length = window(move.var)
            assert length == size
            memory[write // 4 : (write + size) // 4] = memory[read // 4 : (read + size) // 4]
        for group, base in enumerate(src):
            for i, (width, _, col) in enumerate(windows):
                start = targets[group * len(windows) + i][0] // 4
                original = base // 4 + col
                assert memory[start : start + width] == list(range(original, original + width))

    def test_swapped_sibling_snapshots(self, ascend_backend):
        # Both destination slots receive overlapping, agreeing slices.
        # One source is a view into a snapshot, the other stays in its slot
        # until both of its reads finish.
        program = _branch_slice_program([(64, 0, 0), (64, 8, 8)], swap=True)
        with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
            branch, stmts = _allocated_branch(program)
        moves = _tile_moves(stmts)
        assert len(moves) == 5

        def window(var: ir.Var) -> tuple[int, int]:
            tile = var.type
            assert isinstance(tile, ir.TileType) and tile.memref is not None
            return _const_offset(tile.memref), tile.memref.size_

        assert window(moves[0].var)[1] == 72 * 4
        assert sorted(window(move.var) for move in moves[1:]) == sorted(
            window(result) for result in branch.return_vars
        )

    def test_slot_size_is_the_largest_tile_on_any_slot(self):
        """Slots are uniform, so one slot must hold the biggest bound tile.

        A per-slot size would make `index * slot_size` an inconsistent stride.
        """
        buf = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                big_out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                small_out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[32, 32], pl.FP32]]:
                big: pl.Tile[[64, 64], pl.FP32, buf[0], pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                r_big: pl.Tensor[[64, 64], pl.FP32] = pl.store(big, [0, 0], big_out)
                small: pl.Tile[[32, 32], pl.FP32, buf[1], pl.Mem.Vec] = pl.load(
                    a, [0, 0], [32, 32], target_memory=pl.Mem.Vec
                )
                r_small: pl.Tensor[[32, 32], pl.FP32] = pl.store(small, [0, 0], small_out)
                return r_big, r_small

        after = passes.init_mem_ref()(Before)
        memrefs = _tile_memrefs(after)
        slot_size = 64 * 64 * 4
        # Slots are uniform: the allocation is 2 x the LARGEST bound tile...
        assert f"{2 * slot_size}" in _alloc_lines(after)[0]
        assert memrefs["big"].size_ == memrefs["small"].size_ == slot_size
        # ...so the small tile still starts one *full* slot in, not one small tile in.
        assert _const_offset(memrefs["small"]) == slot_size

    def test_runtime_slot_index_reaches_the_address(self, ascend_backend):
        """`l0c[i % 2]` rotates at runtime — the whole point of slots.

        The index survives as an expression through SSA renaming and pass
        rebuilds, and InitMemRef scales it into the byte offset, so the address
        is computed per iteration rather than baked to slot 0.
        """
        l0c = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[256, 64], pl.FP32],
                seed: pl.Tensor[[64, 64], pl.FP32],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                initial = pl.load(seed, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
                for i, (acc_i,) in pl.range(4, init_values=(initial,)):
                    t: pl.Tile[[64, 64], pl.FP32, l0c[i % 2], pl.Mem.Vec] = pl.load(
                        a, [i * 64, 0], [64, 64], target_memory=pl.MemorySpace.Vec
                    )
                    acc_next: pl.Tile[[64, 64], pl.FP32] = pl.add(acc_i, t)
                    r = pl.yield_(acc_next)
                out: pl.Tensor[[64, 64], pl.FP32] = pl.store(r, [0, 0], output)
                return out

        # Through AllocateMemoryAddr: a dynamic address must survive, not collapse
        # to a constant (which would silently address slot 0 every iteration).
        after = _run_full_pipeline(Before, "AllocateMemoryAddr")
        rotated = [
            mr for name, mr in _tile_memrefs(after).items() if not isinstance(mr.byte_offset_, ir.ConstInt)
        ]
        assert rotated, "the runtime slot address folded to a constant"

        dsa_after = _run_dsa_rp_pipeline(Before)
        dsa_rotated = [
            mr
            for name, mr in _tile_memrefs(dsa_after).items()
            if not isinstance(mr.byte_offset_, ir.ConstInt)
        ]
        assert dsa_rotated, "DSA-RP folded the runtime slot address to a constant"

    def test_unsubscripted_declaration_is_unchanged(self):
        """A declaration with one slot behaves exactly as before slots existed."""
        scratch = pl.MemRef()

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, scratch, pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                return pl.store(t0, [0, 0], out)

        memrefs = _tile_memrefs(passes.init_mem_ref()(Before))
        assert memrefs["t0"].size_ == 64 * 64 * 4
        assert _const_offset(memrefs["t0"]) == 0

    def test_different_slots_may_be_live_together(self, ascend_backend):
        """Two slots co-live is the ping-pong, not a conflict.

        The co-liveness check keys on the slot, not the allocation; keying on the
        allocation would reject exactly the pattern slots exist for.
        """
        l0c = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, l0c[0], pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, l0c[1], pl.Mem.Vec] = pl.exp(t0)
                t2: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.add(t0, t1)
                return pl.store(t2, [0, 0], out)

        bases = set(_base_names(_run_memory_pipeline(Before)).values())
        assert "l0c" in bases

    def test_slots_reserve_the_whole_allocation(self, ascend_backend):
        """A multi-slot declaration must reserve every slot, not just the largest one.

        Each slot MemRef is sized to its own slot — that is what keeps `MayAlias`
        from calling the two halves of a ping-pong aliased. The *buffer* underneath
        them is still `slots x slot_size`, and the address allocator has to reserve
        that much: sizing the buffer from the largest member reserves one slot and
        lets the next allocation land exactly on top of slot 1.

        The declaration is named `aaa` so it sorts first — addresses are handed out
        in name order, so this puts the other buffers after it, where a short
        reservation collides.
        """
        aaa = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                o1: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                o2: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                m0: pl.Tile[[64, 64], pl.FP32, aaa[0], pl.Mem.Vec] = pl.tile.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                m1: pl.Tile[[64, 64], pl.FP32, aaa[1], pl.Mem.Vec] = pl.tile.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                x: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                y: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.tile.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                s1: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.tile.add(m0, x)
                s2: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.tile.add(m1, y)
                r1: pl.Tensor[[64, 64], pl.FP32] = pl.tile.store(s1, [0, 0], o1)
                r2: pl.Tensor[[64, 64], pl.FP32] = pl.tile.store(s2, [0, 0], o2)
                return r1, r2

        # Driven directly: AllocateMemoryAddr only runs on InCore functions, and the
        # Default strategy skips it entirely under the PTOAS planner.
        placements = {
            "PYPTO": passes.allocate_memory_addr()(_run_memory_pipeline(Before)),
            "DSA_RP": _run_dsa_rp_pipeline(Before),
        }
        for planner, after in placements.items():
            ranges = _tile_byte_ranges(after)
            assert len(ranges) >= 4, f"{planner}: expected addressed tiles, got {ranges}"
            # Slot 1 must sit inside its own allocation's reservation, so nothing
            # on a different base may overlap it.
            for name_a, base_a, start_a, end_a in ranges:
                for name_b, base_b, start_b, end_b in ranges:
                    if base_a >= base_b:
                        continue
                    assert not (start_a < end_b and start_b < end_a), (
                        f"{planner}: {name_a} [{start_a}, {end_a}) on '{base_a}' overlaps "
                        f"{name_b} [{start_b}, {end_b}) on '{base_b}'"
                    )

    def test_slots_round_trip(self):
        """The printed form carries both `slots=` and the subscript.

        Without `slots=` the reparsed subscript would be out of range; without the
        subscript every slot would collapse onto slot 0.
        """
        l0c = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, l0c[0], pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, l0c[1], pl.Mem.Vec] = pl.exp(t0)
                return pl.store(t1, [0, 0], out)

        dumped = Before.as_python()
        assert 'pl.MemRef("l0c", slots=2)[1]' in dumped, dumped
        ir.assert_structural_equal(Before, pl.parse_program(dumped))

    def test_slots_survive_serialization_embedded_in_a_tile_type(self):
        """`ir.serialize` / `ir.deserialize` must keep a slot binding a declaration.

        A MemRef inside a TileType goes through the type serializer, not the node
        one, so the standalone-MemRef tests do not cover it. Two things have to
        survive, and each fails differently:

        * the slot fields — dropping them takes `is_pinned_` too, so the
          declaration reads back as an ordinary compiler allocation that
          InitMemRef no longer treats as declared;
        * the **shared base identity** — allocation identity is base_ *pointer*
          identity, but the wire format names the base, so a reader that mints a
          fresh Var per MemRef splits one declaration into one allocation per
          slot. Both slots are needed to see it; a single-slot program round trips
          fine either way.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("buf", slots=2)[0], pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("buf", slots=2)[1], pl.Mem.Vec] = pl.exp(t0)
                return pl.store(t1, [0, 0], out)

        after = ir.deserialize(ir.serialize(Before))
        assert isinstance(after, ir.Program)
        ir.assert_structural_equal(after, Before)

        memrefs = _tile_memrefs(after)
        for name, slot in (("t0", 0), ("t1", 1)):
            memref = memrefs[name]
            assert memref.is_pinned_, f"'{name}' came back as a compiler allocation"
            assert memref.slot_count_ == 2
            assert isinstance(memref.slot_index_, ir.ConstInt) and memref.slot_index_.value == slot
        # The two slots must still name ONE allocation...
        assert memrefs["t0"].base_ is memrefs["t1"].base_, "the round trip split the shared base"
        # ...which is what makes InitMemRef emit a single allocation for the set.
        resolved = passes.init_mem_ref()(after)
        assert len(_alloc_lines(resolved)) == 1, _alloc_lines(resolved)

    def test_runtime_slot_index_round_trips_under_variable_renaming(self):
        """A slot index must print with the *disambiguated* name of the var it names.

        Two sibling loops both written `i` are distinct Vars, so the printer renames
        one of them. The slot index lives inside a type annotation and so prints
        through its own printer — if that printer does not inherit the rename map it
        emits the bare `i`, which on reparse rebinds the address to the other loop's
        variable and silently changes which slot is read.
        """
        l0c = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[256, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                for i in pl.range(2):
                    x: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.load(
                        a, [i * 64, 0], [64, 64], target_memory=pl.MemorySpace.Vec
                    )
                    pl.store(x, [0, 0], out)
                for i in pl.range(2):
                    t: pl.Tile[[64, 64], pl.FP32, l0c[i % 2], pl.Mem.Vec] = pl.load(
                        a, [i * 64, 0], [64, 64], target_memory=pl.MemorySpace.Vec
                    )
                    pl.store(t, [0, 0], out)
                return out

        dumped = Before.as_python()
        # Whatever the second loop variable is renamed to, the slot index must use
        # that same name — not the first loop's.
        second_loop = dumped.split("pl.range(2):")[2]
        loop_var = dumped.split("pl.range(2):")[1].rsplit("for ", 1)[1].split(" in ")[0]
        assert f'l0c", slots=2)[{loop_var} % 2]' in second_loop, dumped
        ir.assert_structural_equal(Before, pl.parse_program(dumped))


class TestSlotInvariants:
    """Things outside the passes that must keep a declaration a declaration."""

    def test_substitution_preserves_the_declaration_and_follows_the_slot_index(self):
        """The generic mutator must carry the slot fields and rewrite the index.

        `substitute_expr` rebuilds any MemRef whose base or offset changed. Rebuilding
        it from base/offset/size alone silently demotes a declaration to a compiler
        allocation mid-pipeline; and a slot index naming a substituted Var has to
        follow that substitution or it dangles on the old Var.
        """
        span = ir.Span("f.py", 1, 0, 1, 1)
        i = ir.Var("i", ir.ScalarType(ir.INDEX), span)
        j = ir.Var("j", ir.ScalarType(ir.INDEX), span)
        base = ir.Var("l0c", ir.PtrType(), span)
        other_base = ir.Var("other", ir.PtrType(), span)
        declared = ir.MemRef(base, 0, 0, span, True, 2, i)

        # Substituting the *base* must not drop the declaration fields.
        rebased = ir.substitute_expr(declared, [(base, other_base)])
        assert isinstance(rebased, ir.MemRef)
        assert rebased.is_pinned_, "substitution demoted a declaration to a compiler allocation"
        assert rebased.slot_count_ == 2
        assert rebased.slot_index_ is i

        # Substituting the *index* must rewrite it.
        reindexed = ir.substitute_expr(declared, [(i, j)])
        assert isinstance(reindexed, ir.MemRef)
        assert reindexed.slot_index_ is j, "slot index still refers to the old Var"
        assert reindexed.is_pinned_ and reindexed.slot_count_ == 2

    def test_declaration_ctor_keeps_its_positional_arguments(self):
        """`slots` is a keyword; it must not displace the existing positional `span`."""
        span = ir.Span("f.py", 1, 0, 1, 1)
        assert ir.MemRef(span).is_pinned_
        assert ir.MemRef("buf", span).base_.name_hint == "buf"
        assert ir.MemRef(slots=2).slot_count_ == 2
        assert ir.MemRef("buf", slots=2).slot_count_ == 2

    def test_rejects_a_slot_count_that_overflows_the_total_size(self):
        """`slots x slot_size` is author-controlled, so wrapping must not size a buffer.

        Wrapping would turn an absurd request into a *small* allocation and then hand
        out addresses inside it.
        """
        huge = pl.MemRef(slots=2**60)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t: pl.Tile[[64, 64], pl.FP32, huge[0], pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                return pl.store(t, [0, 0], out)

        with pytest.raises(ValueError, match="overflows a 64-bit size"):
            passes.init_mem_ref()(Before)

    def test_unbound_slots_still_count_against_the_space_limit(self, ascend_backend):
        """A slot nothing is bound to still occupies memory.

        Each slot MemRef spans only its own slot, so 12 slots with one tile bound
        would be counted as one slot if the footprint were reconstructed from the
        addressed tiles — and a buffer well over the space's capacity would compile
        clean.
        """
        big = pl.MemRef(slots=12)  # 12 x 16 KB = 192 KB > the Vec space

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t: pl.Tile[[64, 64], pl.FP32, big[0], pl.Mem.Vec] = pl.tile.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                return pl.tile.store(t, [0, 0], out)

        with pytest.raises(ValueError, match="exceeds platform limit"):
            passes.allocate_memory_addr()(_run_memory_pipeline(Before))

    def test_a_runtime_slot_index_does_not_hide_an_oversized_allocation(self, ascend_backend):
        """The capacity check must not depend on any tile's address being constant.

        With a runtime index there is no constant offset to add up, so a footprint
        reconstructed from addressed tiles sees nothing at all — and the same 192 KB
        buffer that is rejected above would sail through.
        """
        big = pl.MemRef(slots=12)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[768, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                for i in pl.range(12):
                    t: pl.Tile[[64, 64], pl.FP32, big[i % 12], pl.Mem.Vec] = pl.tile.load(
                        a, [i * 64, 0], [64, 64], target_memory=pl.Mem.Vec
                    )
                    out = pl.tile.store(t, [0, 0], out)
                return out

        with pytest.raises(ValueError, match="exceeds platform limit"):
            passes.allocate_memory_addr()(_run_memory_pipeline(Before))

    def test_binding_only_a_high_slot_does_not_overstate_the_footprint(self, ascend_backend):
        """Nothing forces the author to use slot 0, and skipping it costs nothing.

        `slots=8` reserves 128 KB, which fits. Deriving the buffer's base from the
        lowest bound tile would place it at slot 7's address and count 240 KB, so a
        legal program would be rejected.
        """
        hi = pl.MemRef(slots=8)

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t: pl.Tile[[64, 64], pl.FP32, hi[7], pl.Mem.Vec] = pl.tile.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                return pl.tile.store(t, [0, 0], out)

        after = passes.allocate_memory_addr()(_run_memory_pipeline(Before))
        assert f"{8 * 64 * 64 * 4}" in _alloc_lines(after)[0], _alloc_lines(after)


class TestSlotRejects:
    """Slot subscripts the compiler must refuse."""

    def test_rejects_out_of_range_constant_slot(self):
        """A constant index outside the declared count is a compile-time error."""
        l0c = pl.MemRef(slots=2)

        with pytest.raises(ParserTypeError, match="out of range"):

            @pl.program
            class Before:
                @pl.function
                def main(
                    self,
                    a: pl.Tensor[[64, 64], pl.FP32],
                    out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                ) -> pl.Tensor[[64, 64], pl.FP32]:
                    t: pl.Tile[[64, 64], pl.FP32, l0c[5], pl.Mem.Vec] = pl.load(
                        a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                    )
                    return pl.store(t, [0, 0], out)

    def test_rejects_disagreeing_slot_counts_with_disjoint_uses(self):
        """One name, one slot count — even when no later use re-checks it.

        The "already recorded" sentinel must be a count no declaration can carry.
        With 1 as the sentinel, an unsubscripted declaration recorded first never
        consumed it, so a later `slots=2` on the same name silently overwrote it.

        Overlapping uses hide that: the collector visits a Var at every occurrence,
        so a 1-slot tile still live across the 2-slot declaration gets re-checked
        and trips the mismatch anyway. Here each tile is fully consumed before the
        next declaration appears, so the overwrite is the only thing standing
        between the author and an allocation sized from a declaration they
        contradicted.
        """
        with pytest.raises(ValueError, match="disagree on how many slots"):

            @pl.program
            class Before:
                @pl.function
                def main(
                    self,
                    a: pl.Tensor[[64, 64], pl.FP32],
                    o1: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                    o2: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                ) -> tuple[pl.Tensor[[64, 64], pl.FP32], pl.Tensor[[64, 64], pl.FP32]]:
                    t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("buf"), pl.Mem.Vec] = pl.load(
                        a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                    )
                    r0: pl.Tensor[[64, 64], pl.FP32] = pl.store(t0, [0, 0], o1)
                    t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("buf", slots=2)[1], pl.Mem.Vec] = pl.load(
                        a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                    )
                    r1: pl.Tensor[[64, 64], pl.FP32] = pl.store(t1, [0, 0], o2)
                    return r0, r1

            passes.init_mem_ref()(Before)

    def test_rejects_zero_slots_at_construction(self):
        """`slots=0` is refused where it is written, not as a 0-byte allocation later."""
        with pytest.raises(ValueError, match="at least one slot"):
            pl.MemRef(slots=0)
        with pytest.raises(ValueError, match="at least one slot"):
            pl.MemRef("named", slots=0)

    def test_rejects_subscripting_a_single_slot_declaration(self):
        """Subscripting something with one slot is a mistake worth naming."""
        scratch = pl.MemRef()

        with pytest.raises(ParserTypeError, match="single slot"):

            @pl.program
            class Before:
                @pl.function
                def main(
                    self,
                    a: pl.Tensor[[64, 64], pl.FP32],
                    out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
                ) -> pl.Tensor[[64, 64], pl.FP32]:
                    t: pl.Tile[[64, 64], pl.FP32, scratch[0], pl.Mem.Vec] = pl.load(
                        a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                    )
                    return pl.store(t, [0, 0], out)

    def test_rejects_two_tiles_co_live_on_one_slot(self, ascend_backend):
        """Same slot, overlapping lifetimes — still data corruption."""
        l0c = pl.MemRef(slots=2)

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, l0c[0], pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, l0c[0], pl.Mem.Vec] = pl.exp(t0)
                t2: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.add(t0, t1)
                return pl.store(t2, [0, 0], out)

        with pytest.raises(ValueError, match="same slot"):
            _run_memory_pipeline(Before)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("buffer_ir", [False, True])
class TestDeclaredAliasContracts:
    """The operation still reads its input at the point where it writes its result."""

    @staticmethod
    def _allocate(source, planner, buffer_ir):
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            program = pl.parse_program(source)
            if planner == passes.MemoryPlanner.DSA_RP:
                prepared = passes.materialize_semantic_aliases()(passes.init_mem_ref()(program))
            else:
                prepared = _run_memory_pipeline(program)
            return _tile_memrefs(passes.allocate_memory_addr()(prepared))

    @pytest.mark.parametrize(
        ("op", "dst", "allowed"),
        [("recip", "ping", False), ("recip", "pong", True), ("exp", "ping", True)],
    )
    def test_last_read(self, ascend_backend, planner, buffer_ir, op, dst, allowed):
        source = f"""
@pl.program
class LastRead:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
        x: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
        y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("{dst}"), pl.Mem.Vec] = pl.tile.{op}(x)
        pl.store(y, [0, 0], out)
"""
        if not allowed:
            with pytest.raises(ValueError, match=r"tile.recip.*disjoint.*ping"):
                self._allocate(source, planner, buffer_ir)
            return
        refs = self._allocate(source, planner, buffer_ir)
        assert (_const_offset(refs["x"]) == _const_offset(refs["y"])) == (dst == "ping")

    @pytest.mark.parametrize(("src", "dst"), [("0", "1"), ("i % 2", "i % 2"), ("i % 2", "(i + 1) % 2")])
    def test_same_or_rotating_slot(self, ascend_backend, planner, buffer_ir, src, dst):
        source = f"""
@pl.program
class Slots:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
        for i in pl.range(8):
            x: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[{src}], pl.Mem.Vec] = (
                pl.load(a, [0, 0], [8, 32])
            )
            y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[{dst}], pl.Mem.Vec] = pl.tile.recip(x)
            pl.store(y, [0, 0], out)
"""
        if src == dst:
            with pytest.raises(ValueError, match=r"tile.recip.*disjoint.*ping"):
                self._allocate(source, planner, buffer_ir)
            return
        refs = self._allocate(source, planner, buffer_ir)
        if src == "0":
            assert _const_offset(refs["y"]) - _const_offset(refs["x"]) == 1024
        else:
            assert not isinstance(refs["y"].byte_offset_, ir.ConstInt)

    @pytest.mark.parametrize(
        ("op", "rows", "cols", "row", "col", "allowed"),
        [
            ("exp", 8, 32, 0, 0, True),
            ("exp", 8, 64, 0, 0, False),
            ("exp", 8, 64, 0, 16, False),
            ("recip", 8, 64, 1, 32, False),
            ("recip", 8, 64, 2, 0, True),
        ],
    )
    def test_slice_vs_prefix(self, ascend_backend, planner, buffer_ir, op, rows, cols, row, col, allowed):
        # A 4x32 result uses 512 bytes, even though its declared slot holds
        # the full parent. In the 64-column parent, row 2 starts at byte 512.
        source = f"""
@pl.program
class Prefix:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[{rows}, {cols}], pl.FP32], out: pl.Out[pl.Tensor[[4, 32], pl.FP32]]):
        x: pl.Tile[[{rows}, {cols}], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = (
            pl.load(a, [0, 0], [{rows}, {cols}])
        )
        v = pl.tile.slice(x, [4, 32], [{row}, {col}])
        y: pl.Tile[[4, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.tile.{op}(v)
        pl.store(y, [0, 0], out)
"""
        if not allowed:
            with pytest.raises(ValueError, match=rf"tile.{op}.*disjoint.*ping"):
                self._allocate(source, planner, buffer_ir)
            return
        refs = self._allocate(source, planner, buffer_ir)
        assert _const_offset(refs["v"]) - _const_offset(refs["y"]) == (row * cols + col) * 4

    @pytest.mark.parametrize("kind", ["branch", "two_views", "two_roots", "loop"])
    @pytest.mark.parametrize("cols", [32, 64])
    def test_identity_join_pitch(self, ascend_backend, planner, buffer_ir, kind, cols):
        source = f"""
@pl.program
class Pitch:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, {cols}], pl.FP32], flag: pl.Scalar[pl.INT32],
             out: pl.Out[pl.Tensor[[4, 32], pl.FP32]]):
        x: pl.Tile[[8, {cols}], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, {cols}])
        v = pl.tile.slice(x, [4, 32], [0, 0])
"""
        if kind == "loop":
            source += """
        for i, (state,) in pl.range(3, init_values=(v,)):
            r = pl.yield_(state)
"""
        elif kind == "two_roots":
            source += f"""
        if flag > 0:
            r = pl.yield_(v)
        else:
            z: pl.Tile[[8, {cols}], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = (
                pl.load(a, [0, 0], [8, {cols}])
            )
            vv = pl.tile.slice(z, [4, 32], [0, 0])
            r = pl.yield_(vv)
"""
        else:
            rhs = "v" if kind == "branch" else "pl.tile.slice(x, [4, 32], [0, 0])"
            source += f"""
        if flag > 0:
            r = pl.yield_(v)
        else:
            vv = {rhs}
            r = pl.yield_(vv)
"""
        source += """
        y: pl.Tile[[4, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.exp(r)
        pl.store(y, [0, 0], out)
"""
        if cols == 64:
            with pytest.raises(ValueError, match=r"tile.exp.*exact or disjoint.*ping"):
                self._allocate(source, planner, buffer_ir)
            return
        refs = self._allocate(source, planner, buffer_ir)
        assert _const_offset(refs["v"]) == _const_offset(refs["y"])

    @pytest.mark.parametrize("kind", ["branch", "loop"])
    @pytest.mark.parametrize("cols", [32, 48, 64])
    def test_mixed_pitch_join(self, ascend_backend, planner, buffer_ir, kind, cols):
        # One path forwards a dense tile or a slice. The other forwards a slice
        # with a 256-byte row pitch, so a dense result cannot reuse the slot.
        source = """
@pl.program
class MixedPitch:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 64], pl.FP32], flag: pl.Scalar[pl.INT32],
             out: pl.Out[pl.Tensor[[4, 32], pl.FP32]]):
        x: pl.Tile[[8, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 64])
        v = pl.tile.slice(x, [4, 32], [0, 0])
"""
        if kind == "loop":
            source += "        for i, (state,) in pl.range(3, init_values=(v,)):\n"
        else:
            source += """
        if flag > 0:
            r = pl.yield_(v)
        else:
"""
        rhs = "z" if cols == 32 else "pl.tile.slice(z, [4, 32], [0, 0])"
        source += f"""
            z: pl.Tile[[4, {cols}], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = (
                pl.load(a, [0, 0], [4, {cols}])
            )
            w = {rhs}
            r = pl.yield_(w)
        y: pl.Tile[[4, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.exp(r)
        pl.store(y, [0, 0], out)
"""
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            with pytest.raises(ValueError, match=r"tile.exp.*exact or disjoint.*ping"):
                _run_full_pipeline(pl.parse_program(source), "AllocateMemoryAddr")

    def test_backedge_changes_pitch_inside_loop(self, ascend_backend, planner, buffer_ir):
        # The first iteration sees a dense tile. On later iterations even a
        # view created before the yield must use the backedge's row pitch.
        source = """
@pl.program
class Backedge:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 64], pl.FP32], out: pl.Out[pl.Tensor[[4, 32], pl.FP32]]):
        x: pl.Tile[[4, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [4, 32])
        for i, (state,) in pl.range(3, init_values=(x,)):
            v = pl.tile.slice(state, [4, 32], [0, 0])
            y: pl.Tile[[4, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.exp(v)
            pl.store(y, [0, 0], out)
            z: pl.Tile[[8, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 64])
            w = pl.tile.slice(z, [4, 32], [0, 0])
            r = pl.yield_(w)
"""
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            with pytest.raises(ValueError, match=r"tile.exp.*exact or disjoint.*ping"):
                _run_full_pipeline(pl.parse_program(source), "AllocateMemoryAddr")

    def test_contiguous_vector_slice(self, ascend_backend, planner, buffer_ir):
        source = """
@pl.program
class Vector:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[64], pl.FP32], out: pl.Out[pl.Tensor[[32], pl.FP32]]):
        x: pl.Tile[[64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0], [64])
        v = pl.tile.slice(x, [32], [0])
        y: pl.Tile[[32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.exp(v)
        pl.store(y, [0], out)
"""
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            _run_full_pipeline(pl.parse_program(source), "AllocateMemoryAddr")

    @pytest.mark.parametrize("cols", [32, 64])
    def test_reshaped_window(self, ascend_backend, planner, buffer_ir, cols):
        source = f"""
@pl.program
class Reshape:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, {cols}], pl.FP32], out: pl.Out[pl.Tensor[[8, 16], pl.FP32]]):
        x: pl.Tile[[8, {cols}], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, {cols}])
        v = pl.tile.slice(x, [4, 32], [0, 0])
        s = pl.tile.reshape(v, [8, 16])
        y: pl.Tile[[8, 16], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.exp(s)
        pl.store(y, [0, 0], out)
"""
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            if cols == 64:
                with pytest.raises(ValueError, match=r"tile.exp.*exact or disjoint.*ping"):
                    _run_full_pipeline(pl.parse_program(source), "AllocateMemoryAddr")
                return
            _run_full_pipeline(pl.parse_program(source), "AllocateMemoryAddr")

    @pytest.mark.parametrize("dst", ["mask_buf", "value_buf"])
    def test_sel_operand_contract(self, ascend_backend, planner, buffer_ir, dst):
        source = f"""
@pl.program
class Select:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        x: pl.Tile[[16, 16], pl.FP32, pl.MemRef("value_buf"), pl.Mem.Vec] = pl.load(a, [0, 0], [16, 16])
        mask: pl.Tile[[16, 32], pl.UINT8, pl.MemRef("mask_buf"), pl.Mem.Vec] = pl.cmp(x, x, cmp_type=0)
        tmp = pl.create_tile([1, 32], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        y: pl.Tile[[16, 16], pl.FP32, pl.MemRef("{dst}"), pl.Mem.Vec] = pl.sel(mask, x, x, tmp)
        pl.store(y, [0, 0], out)
"""
        if dst == "mask_buf":
            with pytest.raises(ValueError, match=r"tile.sel.*disjoint.*mask_buf"):
                self._allocate(source, planner, buffer_ir)
            return
        refs = self._allocate(source, planner, buffer_ir)
        assert _const_offset(refs["x"]) == _const_offset(refs["y"])

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
    @pytest.mark.parametrize("dtype", ["BF16", "FP16"])
    def test_narrow_cast(self, ascend_backend, planner, buffer_ir, dtype):
        # A5 permits narrowing in Tile IR. Only FP16 has a matching Buffer
        # conversion recipe, whose destination must be disjoint.
        source = f"""
@pl.program
class Cast:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], out: pl.Out[pl.Tensor[[8, 32], pl.{dtype}]]):
        x: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
        y: pl.Tile[[8, 32], pl.{dtype}, pl.MemRef("ping"), pl.Mem.Vec] = (
            pl.tile.cast(x, target_type=pl.{dtype}, mode="none")
        )
        pl.store(y, [0, 0], out)
"""
        if ascend_backend == BackendType.Ascend910 or (dtype == "FP16" and buffer_ir):
            with pytest.raises(ValueError, match=r"tile.cast.*disjoint.*ping"):
                self._allocate(source, planner, buffer_ir)
            return
        refs = self._allocate(source, planner, buffer_ir)
        assert _const_offset(refs["x"]) == _const_offset(refs["y"])

    def test_delayed_tuple_projection(self, ascend_backend, planner, buffer_ir):
        source = """
@pl.program
class Delayed:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 128], pl.FP32], out: pl.Out[pl.Tensor[[8, 128], pl.INT32]]):
        x: pl.Tile[[8, 128], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 128])
        tmp = pl.create_tile([1, 8192], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        pair = pl.tile.gather_compare(x, pl.const(1.0, pl.FP32), tmp, cmp_mode="gt", out_cols=128)
        counts = pair[1]
        indices: pl.Tile[[8, 128], pl.INT32, pl.MemRef("ping"), pl.Mem.Vec] = pair[0]
        pl.store(indices, [0, 0], out)
"""
        with pytest.raises(ValueError, match=r"tile.gather_compare.*disjoint.*ping"):
            self._allocate(source, planner, buffer_ir)


@pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
@pytest.mark.parametrize("buffer_ir", [False, True])
class TestDeclaredWriteLifetime:
    """Track uses of each declared write through metadata aliases and control flow."""

    @staticmethod
    def _allocate(body, planner, buffer_ir):
        source = """
@pl.program
class Writes:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], flag: pl.Scalar[pl.INT32],
             out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
        x: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = (
            pl.load(a, [0, 0], [8, 32])
        )
""" + "\n".join(f"        {line}" for line in body.splitlines())
        return TestDeclaredAliasContracts._allocate(source, planner, buffer_ir)

    @pytest.mark.parametrize(
        ("view", "shape", "offset"),
        [
            ("v = x", "8, 32", 0),
            ("v = pl.tile.slice(x, [4, 32], [4, 0])", "4, 32", 512),
            ("s = pl.tile.slice(x, [4, 32], [4, 0])\nt = s\nv = pl.tile.reshape(t, [8, 16])", "8, 16", 512),
        ],
    )
    @pytest.mark.parametrize(("slot", "read_first"), [(0, False), (0, True), (1, False)])
    def test_descendant_use(self, ascend_backend, planner, buffer_ir, view, shape, offset, slot, read_first):
        # A first read does not retire the view if another consumer follows the write.
        use = "pl.store(v, [0, 0], out)"
        write = (
            f'y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[{slot}], pl.Mem.Vec] = '
            "pl.load(a, [0, 0], [8, 32])"
        )
        body = "\n".join([view, f"v2 = pl.tile.reshape(v, [{shape}])", use, write])
        if not read_first:
            body += "\npl.store(v2, [0, 0], out)"
        body += "\npl.store(y, [0, 0], out)"
        if slot == 0 and not read_first:
            with pytest.raises(ValueError, match=r"v2.*y.*(?:same slot|overlapping ranges).*ping"):
                self._allocate(body, planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["v"]) - _const_offset(refs["x"]) == offset
        assert _const_offset(refs["y"]) - _const_offset(refs["x"]) == slot * 1024

    @pytest.mark.parametrize("reverse", [False, True])
    @pytest.mark.parametrize("after_join", [False, True])
    def test_exclusive_use(self, ascend_backend, planner, buffer_ir, reverse, after_join):
        write = (
            'y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = '
            "pl.load(a, [0, 0], [8, 32])\n    pl.store(y, [0, 0], out)"
        )
        read = "pl.store(v, [0, 0], out)"
        first, second = (read, write) if reverse else (write, read)
        body = f"v = pl.tile.slice(x, [4, 32], [4, 0])\nif flag > 0:\n    {first}\nelse:\n    {second}"
        if after_join:
            with pytest.raises(ValueError, match=r"v.*y.*overlapping ranges.*ping"):
                self._allocate(body + "\n" + read, planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["x"]) == _const_offset(refs["y"])
        assert _const_offset(refs["v"]) == _const_offset(refs["x"]) + 512

    @pytest.mark.parametrize(("trips", "inside"), [(0, True), (1, True), (3, True), (3, False)])
    def test_loop_boundary(self, ascend_backend, planner, buffer_ir, trips, inside):
        # A terminal read/write destroys the invariant input on the next trip.
        write = 'y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = pl.exp(x)'
        body = f"for i in pl.range({trips}):\n    " + (write if inside else "pl.store(x, [0, 0], out)")
        if not inside:
            body += "\n" + write + "\npl.store(y, [0, 0], out)"
        if inside and trips > 1:
            with pytest.raises(ValueError, match=r"x.*y.*same slot.*ping"):
                self._allocate(body, planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["x"]) == _const_offset(refs["y"])

    def test_repeated_opposite_arms(self, ascend_backend, planner, buffer_ir):
        body = """v = pl.tile.slice(x, [4, 32], [4, 0])
for i in pl.range(3):
    if i == 0:
        y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
        pl.store(y, [0, 0], out)
    else:
        pl.store(v, [0, 0], out)"""
        with pytest.raises(ValueError, match=r"v.*y.*overlapping ranges.*ping"):
            self._allocate(body, planner, buffer_ir)

    @pytest.mark.parametrize(
        ("read", "yielded", "read_first"),
        [
            ("state", "y", True),
            ("state", "y", False),
            ("state", "state", True),
            ("x", "y", True),
            ("x", "y", False),
        ],
    )
    def test_carried_read_order(self, ascend_backend, planner, buffer_ir, read, yielded, read_first):
        use = f"pl.store({read}, [0, 0], out)"
        write = (
            'y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = '
            "pl.load(a, [0, 0], [8, 32])"
        )
        first, second = (use, write) if read_first else (write, use)
        body = f"""for i, (state,) in pl.range(3, init_values=(x,)):
    {first}
    {second}
    result = pl.yield_({yielded})
pl.store(result, [0, 0], out)"""
        if (read, yielded, read_first) != ("state", "y", True):
            with pytest.raises(ValueError, match=rf"{read}.*y.*same slot.*ping"):
                self._allocate(body, planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["x"]) == _const_offset(refs["y"])

    @pytest.mark.parametrize("view", [False, True])
    @pytest.mark.parametrize("case", ["direct", "loop", "exclusive", "reverse", "retired"])
    def test_joined_declared_use(self, ascend_backend, planner, buffer_ir, view, case):
        # A join names the same declared slot in either arm. A view of that
        # result retains its write until the last reachable read.
        body = """if flag > 0:
    t: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
    r = pl.yield_(t)
else:
    z: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
    r = pl.yield_(z)
"""
        if view:
            body += "v = pl.tile.slice(r, [4, 32], [4, 0])\n"
        use = "pl.store(v, [0, 0], out)" if view else "pl.store(r, [0, 0], out)"
        write = (
            'y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = '
            "pl.load(a, [0, 0], [8, 32])"
        )
        if case == "direct":
            body += f"{write}\n{use}"
        elif case == "loop":
            body += f"for i in pl.range(3):\n    {use}\n    {write}"
        elif case == "retired":
            body += f"{use}\n{write}"
        else:
            first, second = (write, use) if case == "exclusive" else (use, write)
            body += f"if flag > 1:\n    {first}\nelse:\n    {second}"
        if case in ("direct", "loop"):
            pattern = r"v.*y.*overlapping ranges.*ping" if view else r"r.*y.*same slot.*ping"
            with pytest.raises(ValueError, match=pattern):
                self._allocate(body, planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["t"]) == _const_offset(refs["z"]) == _const_offset(refs["y"])
        if view:
            assert _const_offset(refs["v"]) == _const_offset(refs["t"]) + 512

    @pytest.mark.parametrize("kind", ["loop", "branch"])
    @pytest.mark.parametrize("slot", [0, 1])
    def test_result_uses_destination_slot(self, ascend_backend, planner, buffer_ir, kind, slot):
        # YieldFixup moves the slot-1 producer into the slot-0 result. The
        # producer's old slot is available immediately after the join.
        source = """
@pl.program
class ResultSlot:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], flag: pl.Scalar[pl.INT32],
             out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
        x: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
"""
        if kind == "loop":
            source += """
        for i, (state,) in pl.range(3, init_values=(x,)):
            y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[1], pl.Mem.Vec] = pl.exp(state)
            result = pl.yield_(y)
"""
        else:
            source += """
        if flag > 0:
            result = pl.yield_(x)
        else:
            y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[1], pl.Mem.Vec] = pl.exp(x)
            result = pl.yield_(y)
"""
        source += f"""
        v = pl.tile.slice(result, [4, 32], [4, 0])
        w: pl.Tile[[8,32], pl.FP32, pl.MemRef("ping", slots=2)[{slot}], pl.Mem.Vec] = pl.load(a,[0,0],[8,32])
        pl.store(v, [0, 0], out)
        pl.store(w, [0, 0], out)
"""
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            program = pl.parse_program(source)
            if slot == 0:
                with pytest.raises(ValueError, match=r"v.*w.*overlapping ranges.*ping"):
                    _run_full_pipeline(program, "AllocateMemoryAddr")
                return
            refs = _tile_memrefs(_run_full_pipeline(program, "AllocateMemoryAddr"))
        offsets = {
            name.split("__")[0]: _const_offset(ref) for name, ref in refs.items() if not name.endswith("_mv")
        }
        assert offsets["w"] - offsets["x"] == 1024
        assert offsets["v"] - offsets["x"] == 512

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
    @pytest.mark.parametrize("read_old", [False, True])
    def test_repeated_write_only_destination(self, ascend_backend, planner, buffer_ir, read_old):
        source = """
@pl.program
class Extract:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, a: pl.Tensor[[16, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        src = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        dst: pl.Tile[[16, 16], pl.BF16, pl.MemRef("left"), pl.Mem.Left] = (
            pl.tile.create([16, 16], pl.BF16, target_memory=pl.Mem.Left)
        )
        rhs = pl.tile.move(src, target_memory=pl.Mem.Right)
        for i in pl.range(2):
            updated = pl.tile.extract_into(dst, src, 0, 0)
            pl.store(pl.matmul(updated, rhs), [0, 0], out)
"""
        if read_old:
            # A descriptor sees the latest extract. A saved SSA result still
            # needs the bytes from the extract that produced it.
            source = source.replace(
                "        for i in pl.range(2):",
                "        earlier = pl.tile.extract_into(dst, src, 0, 0)\n        for i in pl.range(2):",
            )
            source += "        pl.store(pl.matmul(earlier, rhs), [0, 0], out)\n"
            with pytest.raises(ValueError, match=r"earlier.*updated.*same slot.*left"):
                TestDeclaredAliasContracts._allocate(source, planner, buffer_ir)
            return
        source += "        pl.store(pl.matmul(dst, rhs), [0, 0], out)\n"
        refs = TestDeclaredAliasContracts._allocate(source, planner, buffer_ir)
        assert _const_offset(refs["dst"]) == _const_offset(refs["updated"])

    def test_fillpad_of_narrower_view_clobbers_parent(self, ascend_backend, planner, buffer_ir):
        body = """narrow = pl.tile.set_validshape(x, 4, 32)
padded = pl.tile.fillpad_inplace(narrow)
pl.store(x, [0, 0], out)"""
        with pytest.raises(ValueError, match=r"x.*padded.*same slot.*ping"):
            self._allocate(body, planner, buffer_ir)

    @pytest.mark.parametrize("overwrite", [False, True])
    def test_fillpad_preserves_valid_payload(self, ascend_backend, planner, buffer_ir, overwrite):
        body = """if flag > 0:
    padded = pl.tile.fillpad_inplace(x)
"""
        if overwrite:
            body += """w: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = (
    pl.load(a, [0, 0], [8, 32])
)
"""
        body += """view = pl.tile.set_validshape(x, 8, 32)
pl.store(view, [0, 0], out)"""
        if overwrite:
            with pytest.raises(ValueError, match=r"view.*w.*same slot.*ping"):
                self._allocate(body, planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["x"]) == _const_offset(refs["padded"])

    @pytest.mark.parametrize(
        ("condition", "exclusive"),
        [("i // 4 % 2 == 1", True), ("i // 4 % 2 == 0", False), ("i // 2 % 2 == 1", False)],
    )
    def test_stage_guard_on_mixed_join(self, ascend_backend, planner, buffer_ir, condition, exclusive):
        source = f"""
@pl.program
class Stages:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], i: pl.Scalar[pl.INDEX],
             out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
        h: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = (
            pl.tile.create([8, 32], pl.FP32, target_memory=pl.Mem.Vec)
        )
        if i // 4 % 2 == 0:
            fresh: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
            current = pl.yield_(fresh)
        else:
            current = pl.yield_(h)
        if {condition}:
            update: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
            result = pl.yield_(current)
        else:
            result = pl.yield_(current)
        pl.store(result, [0, 0], out)
"""
        if exclusive:
            refs = TestDeclaredAliasContracts._allocate(source, planner, buffer_ir)
            assert _const_offset(refs["fresh"]) == _const_offset(refs["update"])
            return
        with pytest.raises(ValueError, match=r"current.*update.*same slot.*ping"):
            TestDeclaredAliasContracts._allocate(source, planner, buffer_ir)

    def test_stage_guard_preserves_loop_result(self, ascend_backend, planner, buffer_ir):
        # Stage 1 sees the last load from the loop, even though the loop
        # result shares the slot of its empty initializer.
        source = """
@pl.program
class AfterLoop:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], b: pl.Tensor[[8, 32], pl.FP32],
             i: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
        h: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = (
            pl.tile.create([8, 32], pl.FP32, target_memory=pl.Mem.Vec)
        )
        for k, (state,) in pl.range(2, init_values=(h,)):
            loaded: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
            prior = pl.yield_(loaded)
        if i % 2 == 0:
            fresh: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
            current = pl.yield_(fresh)
        else:
            current = pl.yield_(prior)
        if i % 2 == 1:
            update: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(b, [0, 0], [8, 32])
            pl.store(update, [0, 0], out)
            result = pl.yield_(current)
        else:
            result = pl.yield_(current)
        pl.store(result, [0, 0], out)
"""
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            with pytest.raises(ValueError, match=r"current.*update.*same slot.*ping"):
                _run_full_pipeline(pl.parse_program(source), "AllocateMemoryAddr")

    @pytest.mark.parametrize("indirect", [False, True])
    def test_stage_guard_preserves_loop_carry(self, ascend_backend, planner, buffer_ir, indirect):
        # For i = 0 the second iteration must return the first iteration's load.
        source = """
@pl.program
class InsideLoop:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], b: pl.Tensor[[8, 32], pl.FP32],
             i: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
        h: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = (
            pl.tile.create([8, 32], pl.FP32, target_memory=pl.Mem.Vec)
        )
        for k, (state,) in pl.range(2, init_values=(h,)):
            step = k + i
            if step % 2 == 0:
                fresh: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
                current = pl.yield_(fresh)
            else:
                current = pl.yield_(state)
            if step % 2 == 1:
                update: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(b, [0, 0], [8, 32])
                pl.store(update, [0, 0], out)
                result = pl.yield_(current)
            else:
                result = pl.yield_(current)
            final = pl.yield_(result)
"""
        if indirect:
            source += """
        alias = final
        view = pl.tile.slice(alias, [8, 32], [0, 0])
        for j, (inner,) in pl.range(2, init_values=(view,)):
            pl.store(inner, [0, 0], out)
            unused = pl.yield_(inner)
"""
        else:
            source += "        pl.store(final, [0, 0], out)\n"
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            with pytest.raises(ValueError, match=r"current.*update.*same slot.*ping"):
                _run_full_pipeline(pl.parse_program(source), "AllocateMemoryAddr")

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
    @pytest.mark.parametrize("binding", ["alias", "view", "nested"])
    def test_forwarded_accumulator_handle(self, ascend_backend, planner, buffer_ir, binding):
        source = """
@pl.program
class ForwardHandle:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, a: pl.Tensor[[16, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        src = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(src, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(src, target_memory=pl.Mem.Right)
        acc: pl.Tile[[16, 16], pl.FP32, pl.MemRef("slot"), pl.Mem.Acc] = (
            pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Acc)
        )
        for i, (state,) in pl.range(2, init_values=(acc,)):
            first = pl.tile.matmul_acc(state, lhs, rhs)
            pl.store(first, [0, 0], out)
"""
        if binding == "nested":
            source += """
            for j, (inner,) in pl.range(2, init_values=(state,)):
                second = pl.tile.matmul_acc(inner, lhs, rhs)
                pl.store(second, [0, 0], out)
                updated = pl.yield_(second)
            result = pl.yield_(updated)
"""
        else:
            value = "state" if binding == "alias" else "pl.tile.slice(state, [16, 16], [0, 0])"
            source += f"""
            handle = {value}
            second = pl.tile.matmul_acc(handle, lhs, rhs)
            pl.store(second, [0, 0], out)
            result = pl.yield_(second)
"""
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            _run_full_pipeline(pl.parse_program(source), "AllocateMemoryAddr")

    def test_mixed_handle_join_preserves_payload(self, ascend_backend, planner, buffer_ir):
        source = """
@pl.program
class MixedHandle:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], b: pl.Tensor[[8, 32], pl.FP32],
             flag: pl.Scalar[pl.INT32], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
        h: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = (
            pl.tile.create([8, 32], pl.FP32, target_memory=pl.Mem.Vec)
        )
        for i, (state,) in pl.range(2, init_values=(h,)):
            if flag > 0:
                fresh: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
                current = pl.yield_(fresh)
            else:
                current = pl.yield_(state)
            update: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(b, [0, 0], [8, 32])
            result = pl.yield_(current)
        pl.store(result, [0, 0], out)
"""
        with passes.PassContext([], memory_planner=planner, enable_buffer_ir=buffer_ir):
            with pytest.raises(ValueError, match=r"current.*update.*same slot.*ping"):
                _run_full_pipeline(pl.parse_program(source), "AllocateMemoryAddr")

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
    @pytest.mark.parametrize("read_old", [False, True])
    def test_created_accumulator_reads_current_slot(self, ascend_backend, planner, buffer_ir, read_old):
        source = """
@pl.program
class Accumulate:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, a: pl.Tensor[[16, 16], pl.BF16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        src = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(src, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(src, target_memory=pl.Mem.Right)
        acc: pl.Tile[[16, 16], pl.FP32, pl.MemRef("slot"), pl.Mem.Acc] = (
            pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Acc)
        )
        first = pl.tile.matmul_acc(acc, lhs, rhs)
        handle: pl.Tile[[16, 16], pl.FP32, pl.MemRef("slot"), pl.Mem.Acc] = (
            pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Acc)
        )
        pl.store(first, [0, 0], out)
        second = pl.tile.matmul_acc(acc, lhs, rhs)
        pl.store(second, [0, 0], out)
"""
        if read_old:
            source += "        pl.store(first, [0, 0], out)\n"
            with pytest.raises(ValueError, match=r"first.*second.*same slot.*slot"):
                TestDeclaredAliasContracts._allocate(source, planner, buffer_ir)
            return
        source += """
        view = pl.tile.slice(acc, [16, 16], [0, 0])
        third = pl.tile.matmul_acc(view, lhs, rhs)
        pl.store(third, [0, 0], out)
        for i, (state,) in pl.range(2, init_values=(acc,)):
            if i == 0:
                fresh = pl.tile.matmul_acc(state, lhs, rhs)
                current = pl.yield_(fresh)
            else:
                current = pl.yield_(state)
            update = pl.tile.matmul_acc(current, lhs, rhs)
            pl.store(update, [0, 0], out)
            result = pl.yield_(update)
"""
        refs = TestDeclaredAliasContracts._allocate(source, planner, buffer_ir)
        assert len({_const_offset(refs[name]) for name in ("acc", "first", "handle", "second")}) == 1

    @pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
    @pytest.mark.parametrize(
        ("row", "overlaps"), [("slot * 192 + 64", False), ("slot * 192 + 32", True), ("other * 192", True)]
    )
    def test_dynamic_l0_rows(self, ascend_backend, planner, buffer_ir, row, overlaps):
        source = f"""
@pl.program
class Windows:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, a: pl.Tensor[[128, 64], pl.BF16], slot: pl.Scalar[pl.INDEX], other: pl.Scalar[pl.INDEX]):
        src = pl.load(a, [0, 0], [128, 64], target_memory=pl.Mem.Mat)
        dst: pl.Tile[[512, 64], pl.BF16, pl.MemRef("right"), pl.Mem.Right] = (
            pl.tile.create([512, 64], pl.BF16, target_memory=pl.Mem.Right)
        )
        lo = pl.tile.slice(dst, [64, 64], [slot * 192, 0])
        hi = pl.tile.slice(dst, [64, 64], [{row}, 0])
        tail = pl.tile.slice(dst, [64, 64], [slot * 192 + 128, 0])
        first = pl.tile.extract_into(lo, src, 0, 0)
        second = pl.tile.extract_into(hi, src, 64, 0)
"""
        first_read = "        result = pl.tile.assemble(dst, first, [slot * 192, 0])\n"
        if overlaps:
            # Isolate the two conflicting extracts before introducing the tail.
            with pytest.raises(ValueError, match=r"first.*second.*same slot.*right"):
                TestDeclaredAliasContracts._allocate(source + first_read, planner, buffer_ir)
            return
        source += "        third = pl.tile.extract_into(tail, src, 0, 0)\n" + first_read
        source += f"""
        middle = pl.tile.assemble(result, second, [{row}, 0])
        final = pl.tile.assemble(middle, third, [slot * 192 + 128, 0])
"""
        refs = TestDeclaredAliasContracts._allocate(source, planner, buffer_ir)
        assert refs["first"].base_ is refs["second"].base_ is refs["third"].base_

    @pytest.mark.parametrize(
        ("shape", "retained", "offset", "overlaps"),
        [
            ("4, 32", "4, 0", "0, 0", False),
            ("4, 32", "0, 0", "4, 0", False),
            ("4, 32", "4, 0", "2, 0", True),
            ("4, 32", "4, 0", "pl.cast(flag, pl.INT64), 0", True),
            ("8, 16", "0, 0", "0, 16", False),
            ("8, 16", "0, 16", "0, 16", True),
        ],
    )
    def test_partial_assemble(self, ascend_backend, planner, buffer_ir, shape, retained, offset, overlaps):
        body = f"""v = pl.tile.slice(x, [{shape}], [{retained}])
patch = pl.load(a, [0, 0], [{shape}], target_memory=pl.Mem.Vec)
updated = pl.tile.assemble(x, patch, [{offset}])
pl.store(v, [0, 0], out)
pl.store(updated, [0, 0], out)"""
        if overlaps:
            with pytest.raises(ValueError, match=r"v.*updated.*overlapping ranges.*ping"):
                self._allocate(body, planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["x"]) == _const_offset(refs["updated"])

    def test_partial_assemble_result_reads_whole_tile(self, ascend_backend, planner, buffer_ir):
        body = """patch = pl.load(a, [0, 0], [4, 32], target_memory=pl.Mem.Vec)
updated = pl.tile.assemble(x, patch, [0, 0])
later = pl.tile.assemble(updated, patch, [4, 0])
pl.store(updated, [0, 0], out)
pl.store(later, [0, 0], out)"""
        with pytest.raises(ValueError, match=r"updated.*later.*same slot.*ping"):
            self._allocate(body, planner, buffer_ir)

    @pytest.mark.parametrize("kind", ["branch", "writeback"])
    @pytest.mark.parametrize("slot", [0, 1])
    def test_shifted_result(self, ascend_backend, planner, buffer_ir, kind, slot):
        body = "v = pl.tile.slice(x, [4, 32], [4, 0])\n"
        if kind == "branch":
            body += """if flag > 0:
    result = pl.yield_(v)
else:
    result = pl.yield_(v)
"""
        else:
            body += """src = pl.load(a, [0, 0], [4, 32], target_memory=pl.Mem.Vec)
result = pl.tile.assemble(v, src, [0, 0])
"""
        body += f"""w: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[{slot}], pl.Mem.Vec] = (
    pl.load(a, [0, 0], [8, 32])
)
pl.store(result, [0, 0], out)
pl.store(w, [0, 0], out)"""
        if slot == 0:
            with pytest.raises(ValueError, match=r"result.*w.*overlapping ranges.*ping"):
                self._allocate(body, planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["v"]) - _const_offset(refs["x"]) == 512
        assert _const_offset(refs["w"]) - _const_offset(refs["x"]) == 1024

    @pytest.mark.parametrize(("rows", "cols", "row", "col"), [(16, 32, 8, 0), (8, 64, 0, 32)])
    def test_disjoint_writebacks(self, ascend_backend, planner, buffer_ir, rows, cols, row, col):
        source = f"""
@pl.program
class Siblings:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[{rows}, {cols}], pl.FP32], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]):
        x: pl.Tile[[{rows}, {cols}], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = (
            pl.load(a, [0, 0], [{rows}, {cols}])
        )
        left = pl.tile.slice(x, [8, 32], [0, 0])
        right = pl.tile.slice(x, [8, 32], [{row}, {col}])
        s1 = pl.load(a, [0, 0], [8, 32], target_memory=pl.Mem.Vec)
        s2 = pl.load(a, [0, 0], [8, 32], target_memory=pl.Mem.Vec)
        result = pl.tile.assemble(left, s1, [0, 0])
        other = pl.tile.assemble(right, s2, [0, 0])
        pl.store(result, [0, 0], out)
        pl.store(other, [0, 0], out)
"""
        refs = TestDeclaredAliasContracts._allocate(source, planner, buffer_ir)
        assert _const_offset(refs["other"]) - _const_offset(refs["result"]) == (row * cols + col) * 4

    @pytest.mark.parametrize(("trips", "slot"), [(3, 0), (1, 0), (3, 1)])
    def test_nested_carry_first_statement(self, ascend_backend, planner, buffer_ir, trips, slot):
        body = f"""for i, (state,) in pl.range(3, init_values=(x,)):
    for j in pl.range({trips}):
        y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[{slot}], pl.Mem.Vec] = pl.exp(state)
        pl.store(y, [0, 0], out)
    w: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = pl.load(a, [0, 0], [8, 32])
    result = pl.yield_(w)
pl.store(result, [0, 0], out)"""
        if trips > 1 and slot == 0:
            with pytest.raises(ValueError, match=r"state.*y.*same slot.*ping"):
                self._allocate(body, planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["y"]) - _const_offset(refs["x"]) == slot * 1024

    def test_isolated_carry_retains_declared_slot(self, ascend_backend, planner, buffer_ir):
        # A private carry can receive a transfer from y, but its storage cannot
        # replace y's declared slot. The original x stays invariant.
        body = """for i, (state,) in pl.range(3, init_values=(x,)):
    y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[1], pl.Mem.Vec] = pl.exp(x)
    result = pl.yield_(y)
pl.store(result, [0, 0], out)"""
        refs = self._allocate(body, planner, buffer_ir)
        assert refs["y"].base_.name_hint == refs["x"].base_.name_hint == "ping"
        assert _const_offset(refs["y"]) - _const_offset(refs["x"]) == 1024

    @pytest.mark.parametrize("old_input", [False, True])
    def test_carried_update(self, ascend_backend, planner, buffer_ir, old_input):
        body = """for i, (state,) in pl.range(3, init_values=(x,)):
    y: pl.Tile[[8, 32], pl.FP32, pl.MemRef("ping", slots=2)[0], pl.Mem.Vec] = pl.exp(state)
    result = pl.yield_(y)
pl.store(result, [0, 0], out)"""
        if old_input:
            with pytest.raises(ValueError, match=r"x.*y.*same slot.*ping"):
                self._allocate(body.replace("pl.exp(state)", "pl.exp(x)"), planner, buffer_ir)
            return
        refs = self._allocate(body, planner, buffer_ir)
        assert _const_offset(refs["x"]) == _const_offset(refs["y"])


class TestReuseControl:
    """MemoryReuse packs unbound tiles as before, and leaves declared ones alone."""

    def test_unbound_tiles_are_still_packed(self, ascend_backend):
        """Baseline: without bindings the packer coalesces the whole chain."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.exp(t0)
                t2: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.exp(t1)
                return pl.store(t2, [0, 0], out)

        bases = set(_base_names(_run_memory_pipeline(Before)).values())
        assert len(bases) == 1, f"expected the packer to coalesce the chain, got {bases}"

    def test_bound_tiles_are_not_packed(self, ascend_backend):
        """The same chain, declared: three allocations survive — no false deps."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("in_buf"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("mid_buf"), pl.Mem.Vec] = pl.exp(t0)
                t2: pl.Tile[[64, 64], pl.FP32, pl.MemRef("out_buf"), pl.Mem.Vec] = pl.exp(t1)
                return pl.store(t2, [0, 0], out)

        bases = _base_names(_run_memory_pipeline(Before))
        assert bases["t0"] == "in_buf"
        assert bases["t1"] == "mid_buf"
        assert bases["t2"] == "out_buf"

    def test_explicit_sharing_is_preserved(self, ascend_backend):
        """Author-chosen sharing survives: t0 and t2 on one allocation, t1 on another.

        Also pins the touching-lifetimes rule: t0's last read is the statement
        producing t1, and t2 is defined after that, so the overlap check accepts
        the pair rather than treating the shared allocation as a conflict.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("pong"), pl.Mem.Vec] = pl.exp(t0)
                t2: pl.Tile[[64, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.exp(t1)
                return pl.store(t2, [0, 0], out)

        bases = _base_names(_run_memory_pipeline(Before))
        assert bases["t0"] == bases["t2"] == "ping"
        assert bases["t1"] == "pong"

    def test_dsa_rp_preserves_legal_explicit_sharing(self, ascend_backend):
        """DSA-RP accepts non-co-live values explicitly sharing one allocation."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("pong"), pl.Mem.Vec] = pl.exp(t0)
                t2: pl.Tile[[64, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.exp(t1)
                return pl.store(t2, [0, 0], out)

        memrefs = _tile_memrefs(_run_dsa_rp_pipeline(Before))
        assert memrefs["t0"].base_.name_hint == memrefs["t2"].base_.name_hint == "ping"
        assert memrefs["t1"].base_.name_hint == "pong"
        assert isinstance(memrefs["t0"].byte_offset_, ir.ConstInt)
        assert isinstance(memrefs["t1"].byte_offset_, ir.ConstInt)
        assert isinstance(memrefs["t2"].byte_offset_, ir.ConstInt)
        assert memrefs["t0"].byte_offset_.value == memrefs["t2"].byte_offset_.value
        assert memrefs["t0"].byte_offset_.value != memrefs["t1"].byte_offset_.value

    def test_unbound_tiles_never_join_a_declared_alloc(self, ascend_backend):
        """An unbound tile packs with other unbound tiles, never into a declared one."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                mine: pl.Tile[[64, 64], pl.FP32, pl.MemRef("mine"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                free0: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.exp(mine)
                free1: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.exp(free0)
                return pl.store(free1, [0, 0], out)

        bases = _base_names(_run_memory_pipeline(Before))
        assert bases["mine"] == "mine"
        assert bases["free0"] != "mine"
        assert bases["free1"] != "mine"

    def test_dsa_rp_keeps_declared_ranges_isolated(self, ascend_backend):
        """DSA-RP preserves declarations although it skips MemoryReuse.

        Every value in this chain has a lifetime-compatible handoff to the next
        and would ordinarily fit at one address. The two declared allocations
        must remain disjoint from each other and from the unbound allocation.
        """

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("in_buf"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("mid_buf"), pl.Mem.Vec] = pl.exp(t0)
                t2: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.exp(t1)
                return pl.store(t2, [0, 0], out)

        after = _run_dsa_rp_pipeline(Before)
        memrefs = _tile_memrefs(after)

        def allocation_range(base_name: str) -> tuple[int, int]:
            matches = [memref for memref in memrefs.values() if memref.base_.name_hint == base_name]
            assert matches, f"missing allocation {base_name}: {memrefs}"
            memref = matches[0]
            assert isinstance(memref.byte_offset_, ir.ConstInt)
            begin = memref.byte_offset_.value
            return begin, begin + memref.size_

        in_range = allocation_range("in_buf")
        mid_range = allocation_range("mid_buf")
        unbound = next(
            memref for memref in memrefs.values() if memref.base_.name_hint not in {"in_buf", "mid_buf"}
        )
        assert isinstance(unbound.byte_offset_, ir.ConstInt)
        unbound_range = (
            unbound.byte_offset_.value,
            unbound.byte_offset_.value + unbound.size_,
        )

        for first, second in (
            (in_range, mid_range),
            (in_range, unbound_range),
            (mid_range, unbound_range),
        ):
            assert first[1] <= second[0] or second[1] <= first[0], (
                f"declared allocation ranges must be disjoint: {first} vs {second}"
            )


class TestPipeline:
    """The binding must survive every pass between the parser and InitMemRef."""

    def test_binding_survives_the_default_pipeline(self, ascend_backend):
        """ConvertToSSA and friends must carry the MemRef through, not drop it."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("pong"), pl.Mem.Vec] = pl.exp(t0)
                return pl.store(t1, [0, 0], out)

        after = _run_full_pipeline(Before, "AllocateMemoryAddr")
        bases = set(_base_names(after).values())
        assert bases == {"ping", "pong"}, f"binding lost in the pipeline, got {bases}"

    def test_binding_survives_nd_flattening(self, ascend_backend):
        """FlattenTileNdTo2D rebuilds the TileType; it must carry the binding over.

        The flattened tile is the same storage, so dropping the MemRef there would
        silently un-bind every ND user-bound tile — no diagnostic, feature gone.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[4, 16, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[4, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[4, 16, 64], pl.FP32]:
                t0: pl.Tile[[4, 16, 64], pl.FP32, pl.MemRef("nd_buf"), pl.Mem.Vec] = pl.load(
                    a, [0, 0, 0], [4, 16, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[4, 16, 64], pl.FP32, pl.MemRef("nd_buf"), pl.Mem.Vec] = pl.exp(t0)
                return pl.store(t1, [0, 0, 0], out)

        after = _run_full_pipeline(Before, "InitMemRef")
        bases = set(_base_names(after).values())
        assert bases == {"nd_buf"}, f"ND binding lost during flattening, got {bases}"

    def test_binding_survives_an_spmd_cube_kernel(self, ascend_backend):
        """A real on-core kernel: pl.spmd over the Mat/Left/Right/Acc chain.

        Every tile here is already 2D, so the ND-flatten path never runs. The
        binding instead has to ride two rebuilds that only fire once a function is
        actually lowered on-core: the ≤2D re-deduction in FlattenTileNdTo2D (whose
        args get substituted to partition views, so nothing passes through
        untouched) and the LHS-Var type sync in InferTileMemorySpace. Both rebuild
        from the RHS Call, whose deduced type never carries a MemRef — reading it
        from there silently un-binds every tile in the only kernel shape that
        matters in practice, with no diagnostic.

        Two Acc slots is the point: one accumulator forces a TSTORE between
        consecutive TMATMULs (issue #2131).
        """
        m, k, n = 16, 128, 128

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                q: pl.Tensor[[m, k], pl.BF16],
                b: pl.Tensor[[k, 2 * n], pl.BF16],
                out: pl.Out[pl.Tensor[[m, 2 * n], pl.FP32]],
            ) -> pl.Tensor[[m, 2 * n], pl.FP32]:
                for _ in pl.spmd(1, name_hint="cube"):
                    q_l1: pl.Tile[[m, k], pl.BF16, pl.Mem.Mat] = pl.load(
                        q, [0, 0], [m, k], target_memory=pl.MemorySpace.Mat
                    )
                    q_l0: pl.Tile[[m, k], pl.BF16, pl.Mem.Left] = pl.tile.extract(
                        q_l1, 0, 0, [m, k], target_memory=pl.MemorySpace.Left
                    )
                    b_l1: pl.Tile[[k, 2 * n], pl.BF16, pl.Mem.Mat] = pl.load(
                        b, [0, 0], [k, 2 * n], target_memory=pl.MemorySpace.Mat
                    )
                    b0: pl.Tile[[k, n], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        b_l1, 0, 0, [k, n], target_memory=pl.MemorySpace.Right
                    )
                    acc0: pl.Tile[[m, n], pl.FP32, pl.MemRef("l0c_ping"), pl.Mem.Acc] = pl.tile.matmul(
                        q_l0, b0
                    )
                    r0: pl.Tensor[[m, 2 * n], pl.FP32] = pl.store(acc0, [0, 0], out)
                    b1: pl.Tile[[k, n], pl.BF16, pl.Mem.Right] = pl.tile.extract(
                        b_l1, 0, n, [k, n], target_memory=pl.MemorySpace.Right
                    )
                    acc1: pl.Tile[[m, n], pl.FP32, pl.MemRef("l0c_pong"), pl.Mem.Acc] = pl.tile.matmul(
                        q_l0, b1
                    )
                    r1 = pl.store(acc1, [0, n], r0)
                return r1

        after = _run_full_pipeline(Before, "AllocateMemoryAddr")
        bases = set(_base_names(after).values())
        assert {"l0c_ping", "l0c_pong"} <= bases, f"binding lost in an spmd kernel, got {bases}"
        pinned = [line for line in _alloc_lines(after) if "pinned=True" in line]
        assert len(pinned) == 2, f"expected two pinned Acc allocations, got {pinned}"

    def test_binding_survives_nd_tile_create_flattening(self, ascend_backend):
        """The rank>2 `tile.create` / `tile.full` rewrite must carry the binding too.

        That path re-deduces the 2D call through the OpRegistry, same as the
        tile.load and generic-op paths — and the deduced type carries no MemRef.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[4, 16, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[4, 16, 64], pl.FP32]],
            ) -> pl.Tensor[[4, 16, 64], pl.FP32]:
                made: pl.Tile[[4, 16, 64], pl.FP32, pl.MemRef("made_buf"), pl.Mem.Vec] = pl.tile.create(
                    [4, 16, 64], pl.FP32, target_memory=pl.Mem.Vec
                )
                loaded: pl.Tile[[4, 16, 64], pl.FP32, pl.Mem.Vec] = pl.load(
                    a, [0, 0, 0], [4, 16, 64], target_memory=pl.Mem.Vec
                )
                summed: pl.Tile[[4, 16, 64], pl.FP32, pl.Mem.Vec] = pl.add(made, loaded)
                return pl.store(summed, [0, 0, 0], out)

        after = _run_full_pipeline(Before, "InitMemRef")
        bases = set(_base_names(after).values())
        assert "made_buf" in bases, f"tile.full binding lost during flattening, got {bases}"

    def test_reparsed_dump_is_not_treated_as_declared(self, ascend_backend):
        """A post-allocation dump also carries MemRefs — those are the compiler's.

        The binding is recognised by the parser's size-0 "derive me" marker, not by
        "a MemRef exists". Re-running the passes over a printed program must not
        promote its compiler allocations into pinned, un-reusable ones.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.exp(t0)
                return pl.store(t1, [0, 0], out)

        dumped = passes.init_mem_ref()(Before).as_python()
        assert "pinned=True" not in dumped
        reparsed = pl.parse_program(dumped)
        # Re-running InitMemRef over the dump must still produce no pinned allocs.
        assert "pinned=True" not in passes.init_mem_ref()(reparsed).as_python()

    def test_declared_allocs_stay_on_distinct_bases(self, ascend_backend):
        """Two declarations survive to AllocateMemoryAddr as two separate allocations.

        Distinct base Ptrs are what "separate allocations" means here — the
        allocator assigns each base its own address range from there.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("pong"), pl.Mem.Vec] = pl.exp(t0)
                return pl.store(t1, [0, 0], out)

        after = _run_full_pipeline(Before, "AllocateMemoryAddr")
        memrefs = _tile_memrefs(after)
        ping, pong = memrefs["t0__ssa_v0"], memrefs["t1__ssa_v0"]
        assert ping.base_.name_hint != pong.base_.name_hint
        assert ping.size_ == pong.size_ == 16384
        # Two allocations reach the allocator, neither folded into the other.
        assert len(_alloc_lines(after)) == 2


class TestRejects:
    """Declarations the compiler must refuse, each with a message that says why."""

    def test_rejects_reaching_one_declaration_through_two_names(self):
        """`b = a` is ambiguous once the variable supplies the name.

        An unnamed declaration is named after its variable, so two names for one
        object would silently become two allocations. Rejecting says which name
        it already goes by.
        """
        source = """
import pypto.language as pl

ping = pl.MemRef()
alias = ping


@pl.program
class Aliased:
    @pl.function
    def main(self, a: pl.Tensor[[64, 64], pl.FP32],
             out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        t0: pl.Tile[[64, 64], pl.FP32, ping, pl.Mem.Vec] = pl.load(a, [0, 0], [64, 64])
        t1: pl.Tile[[64, 64], pl.FP32, alias, pl.Mem.Vec] = pl.exp(t0)
        return pl.store(t1, [0, 0], out)
"""
        with pytest.raises(ParserTypeError, match="also referenced as"):
            pl.parse_program(source)

    def test_rejects_two_declarations_claiming_one_name(self):
        """The reverse ambiguity: two objects, one name, would become one alloc."""
        source = """
import pypto.language as pl

first = pl.MemRef("shared")
second = pl.MemRef("shared")


@pl.program
class Collide:
    @pl.function
    def main(self, a: pl.Tensor[[64, 64], pl.FP32],
             out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        t0: pl.Tile[[64, 64], pl.FP32, first, pl.Mem.Vec] = pl.load(a, [0, 0], [64, 64])
        t1: pl.Tile[[64, 64], pl.FP32, second, pl.Mem.Vec] = pl.exp(t0)
        return pl.store(t1, [0, 0], out)
"""
        with pytest.raises(ParserTypeError, match="both resolve to the name"):
            pl.parse_program(source)

    def test_rejects_binding_a_pipelined_tile(self, ascend_backend):
        """One declared allocation cannot back two in-flight pipeline stages.

        `stage=2` clones the body so iteration i and i+1 overlap; both clones name
        the same allocation, so the tile is co-live with itself. Declaring one and
        asking the compiler to multi-buffer it are mutually exclusive requests —
        explicit slots *replace* pipelining at that level, they do not stack on
        top of it. Rejecting says so; silently honoring one of the two would
        either corrupt data or quietly drop the binding.
        """

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[256, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[256, 64], pl.FP32]],
            ) -> pl.Tensor[[256, 64], pl.FP32]:
                for i, (acc,) in pl.pipeline(0, 256, 64, stage=2, init_values=(out,)):
                    t: pl.Tile[[64, 64], pl.FP32, pl.MemRef("staged"), pl.Mem.Vec] = pl.load(
                        a, [i, 0], [64, 64], target_memory=pl.Mem.Vec
                    )
                    e: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.exp(t)
                    nxt: pl.Tensor[[256, 64], pl.FP32] = pl.store(e, [i, 0], acc)
                    y = pl.yield_(nxt)
                return y

        with pytest.raises(ValueError, match="live at the same time"):
            _run_full_pipeline(Before, "MemoryReuse")

    def test_rejects_overlapping_lifetimes(self, ascend_backend):
        """Two co-live tiles on one allocation would corrupt data, not reuse it."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.InCore)
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                t1: pl.Tile[[64, 64], pl.FP32, pl.MemRef("pong"), pl.Mem.Vec] = pl.exp(t0)
                # Overwrites `ping` while t0 is still needed by the add below.
                t2: pl.Tile[[64, 64], pl.FP32, pl.MemRef("ping"), pl.Mem.Vec] = pl.exp(t1)
                t3: pl.Tile[[64, 64], pl.FP32, pl.MemRef("pong2"), pl.Mem.Vec] = pl.add(t0, t2)
                return pl.store(t3, [0, 0], out)

        with pytest.raises(ValueError, match="live at the same time"):
            _run_memory_pipeline(Before)
        with pytest.raises(ValueError, match="live at the same time"):
            _run_dsa_rp_pipeline(Before)

    def test_rejects_mixed_memory_space(self):
        """One allocation lives in one memory space; bound tiles must agree."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP16],
                out: pl.Out[pl.Tensor[[64, 64], pl.FP16]],
            ) -> pl.Tensor[[64, 64], pl.FP16]:
                vec: pl.Tile[[64, 64], pl.FP16, pl.MemRef("shared"), pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                mat: pl.Tile[[64, 64], pl.FP16, pl.MemRef("shared"), pl.Mem.Mat] = pl.tile.move(
                    vec, target_memory=pl.Mem.Mat
                )
                back: pl.Tile[[64, 64], pl.FP16, pl.Mem.Vec] = pl.tile.move(mat, target_memory=pl.Mem.Vec)
                return pl.store(back, [0, 0], out)

        with pytest.raises(ValueError, match="same memory space"):
            passes.init_mem_ref()(Before)

    def test_rejects_binding_a_view_output(self):
        """A view already IS its source's allocation; it cannot be given its own."""

        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[64, 64], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 128], pl.FP32]],
            ) -> pl.Tensor[[32, 128], pl.FP32]:
                t0: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec] = pl.load(
                    a, [0, 0], [64, 64], target_memory=pl.Mem.Vec
                )
                view: pl.Tile[[32, 128], pl.FP32, pl.MemRef("elsewhere"), pl.Mem.Vec] = pl.reshape(
                    t0, [32, 128]
                )
                return pl.store(view, [0, 0], out)

        with pytest.raises(ValueError, match="lands in its source tile's allocation"):
            passes.init_mem_ref()(Before)

    def test_requires_explicit_memory_space(self):
        """TileType pairs a MemRef with a memory space; the annotation must say which."""
        source = """
import pypto.language as pl


@pl.program
class Bad:
    @pl.function
    def main(self, a: pl.Tensor[[64, 64], pl.FP32],
             out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef("scratch")] = pl.load(a, [0, 0], [64, 64])
        return pl.store(t0, [0, 0], out)
"""
        with pytest.raises(ParserTypeError, match="explicit memory space"):
            pl.parse_program(source)

    def test_rejects_non_literal_declared_name(self):
        """The name identifies the allocation at parse time, so it must be literal."""
        source = """
import pypto.language as pl

NAME = "scratch"


@pl.program
class Bad:
    @pl.function
    def main(self, a: pl.Tensor[[64, 64], pl.FP32],
             out: pl.Out[pl.Tensor[[64, 64], pl.FP32]]) -> pl.Tensor[[64, 64], pl.FP32]:
        t0: pl.Tile[[64, 64], pl.FP32, pl.MemRef(NAME), pl.Mem.Vec] = pl.load(a, [0, 0], [64, 64])
        return pl.store(t0, [0, 0], out)
"""
        with pytest.raises(ParserTypeError, match="string literal"):
            pl.parse_program(source)


class TestLoopCarryRoundtrip:
    """A loop-carry init parameter placed in a compiler buffer must stay printable.

    ``InitMemRef`` gives the carry's init parameter the carry buffer's MemRef, and
    ``MaterializeSemanticAliases`` then folds the carried value onto that same
    buffer. Both steps put a parameter or a binding in a state the DSL surface
    syntax has exactly one way to spell, so both used to break the print -> parse
    -> structural-compare roundtrip the pass pipeline runs under.
    """

    @staticmethod
    def _carry_program():
        @pl.program
        class Before:
            @pl.function
            def main(
                self,
                a: pl.Tensor[[256, 64], pl.FP32],
                # `main` is not an InCore function, so InferTileMemorySpace never places
                # this parameter; spell the DDR carry buffer the test is about.
                seed: pl.Tile[[64, 64], pl.FP32, pl.Mem.DDR],
                output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
            ) -> pl.Tensor[[64, 64], pl.FP32]:
                for i, (acc_i,) in pl.range(4, init_values=(seed,)):
                    t: pl.Tile[[64, 64], pl.FP32] = pl.load(
                        a, [i * 64, 0], [64, 64], target_memory=pl.MemorySpace.Vec
                    )
                    acc_next: pl.Tile[[64, 64], pl.FP32] = pl.add(acc_i, t)
                    r = pl.yield_(acc_next)
                out: pl.Tensor[[64, 64], pl.FP32] = pl.store(r, [0, 0], output)
                return out

        return Before

    def test_signature_memref_base_prints_as_a_string(self, ascend_backend):
        """A parameter's MemRef base must never print as a bare forward reference.

        Python evaluates the signature before the body binds any name, so a base
        Ptr that the body allocates has to be spelled as a string there. Emitting
        the bare identifier made the printed program reparse with ``NameError``.
        """
        after = _run_full_pipeline(self._carry_program(), "InitMemRef")
        printed = after.as_python()
        param_line = next(line for line in printed.splitlines() if line.lstrip().startswith("seed"))
        alloc_line = next(line for line in printed.splitlines() if ".alloc(pl.Mem.DDR" in line)

        # The base really is allocated in the body, so the bare name would be a
        # forward reference in the signature...
        base = alloc_line.split(":")[0].strip()
        # ...and the parameter annotation therefore spells it as a string.
        assert f'pl.MemRef("{base}"' in param_line
        # The body, where the base *is* bound, keeps the bare-name form.
        assert f"pl.MemRef({base}," in printed

        # The quoted name must still resolve to the very Var the body allocates:
        # structural equality ignores MemRefs, so only an identity check catches
        # a reparse that hands the parameter a second, unrelated allocation.
        reparsed = pl.parse_program(printed)  # must not raise
        main = reparsed.get_function("main")
        assert main is not None
        assert isinstance(main.body, ir.SeqStmts)
        alloc = next(s for s in main.body.stmts if isinstance(s, ir.AssignStmt) and s.var.name_hint == base)
        seed_type = main.params[1].type
        assert isinstance(seed_type, ir.TileType)
        assert seed_type.memref is not None
        assert seed_type.memref.base_ is alloc.var

    def test_fixed_output_op_is_not_retargeted_across_memory_spaces(self, ascend_backend):
        """A Vec-only producer must keep its Vec buffer even under a DDR carry.

        The carry's init is a Tile parameter, so it lives in DDR, and the carry
        alias would drag the ``tile.add`` that feeds it onto that DDR buffer.
        But ``tile.add`` is registered ``set_output_memory(Vec)`` — it cannot
        write there. Retargeting it anyway would mint IR claiming a Vec-only op
        produces DDR, and would leave the bound Call's type disagreeing with its
        Var, a pair the DSL cannot spell (the printer emits only the Var's
        annotation, so reparsing retypes the Call and the roundtrip compares
        unequal). Declining leaves the carry yielding a different buffer than
        its init, which ``YieldFixupMutator`` reconciles with a real move.
        """
        after = passes.materialize_semantic_aliases()(_run_full_pipeline(self._carry_program(), "InitMemRef"))
        main = after.get_function("main")
        assert main is not None
        assert isinstance(main.body, ir.SeqStmts)
        loop = next(s for s in main.body.stmts if isinstance(s, ir.ForStmt))
        assert isinstance(loop.body.stmts, ir.SeqStmts)
        add_stmt = next(
            s
            for s in loop.body.stmts
            if isinstance(s, ir.AssignStmt)
            and isinstance(s.value, ir.Call)
            and s.value.op.name == ir.get_op("tile.add").name
        )
        var_type, value_type = add_stmt.var.type, add_stmt.value.type
        assert isinstance(var_type, ir.TileType)
        assert isinstance(value_type, ir.TileType)

        # The op's registered output space wins over the carry's DDR buffer...
        assert var_type.memory_space == ir.MemorySpace.Vec, "a Vec-only op was dragged into DDR"
        # ...and the binding stays internally consistent, so it round-trips.
        assert value_type.memory_space == var_type.memory_space


class TestSubOffsetOverlapValidation:
    """Co-liveness validation must check physical byte ranges across sub-offset views."""

    @staticmethod
    def _run_default_a5(program: ir.Program, planner: passes.MemoryPlanner) -> ir.Program:
        from pypto import backend  # noqa: PLC0415

        backend.reset_for_testing()
        backend.set_backend_type(BackendType.Ascend950)
        with passes.PassContext([], memory_planner=planner):
            return PassManager(OptimizationStrategy.Default).run_passes(program)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize("shift", [0, 32])
    def test_rejects_colive_overlapping_sub_offset_views(self, planner, shift):
        """Partial overlap ([0, 1024) vs [32, 1056)) and exact overlap must both be rejected."""
        program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class Overlap:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        low = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048)
        high = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048, offset={shift})
        a: pl.Tile[[16, 16], pl.FP32, low] = pl.tile.load(x, [0, 0], [16, 16])
        b: pl.Tile[[16, 16], pl.FP32, high] = pl.tile.load(y, [0, 0], [16, 16])
        return pl.tile.store(pl.tile.add(a, b), [0, 0], out)
""")
        expected_pattern = (
            r"Tiles 'a[^']*' and 'b[^']*'.*same slot.*live at the same time"
            if shift == 0
            else (
                r"Tiles 'a[^']*' \(bytes \[0, 1024\)\) and 'b[^']*' \(bytes \[32, 1056\)\)"
                r".*live at the same time"
            )
        )
        with pytest.raises(ValueError, match=expected_pattern):
            self._run_default_a5(program, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_rejects_contained_sub_offset_view(self, planner):
        """A smaller subview strictly contained in a larger co-live tile must be rejected."""
        program = pl.parse_program("""
import pypto.language as pl

@pl.program
class Contained:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[32, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out1: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
        out2: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        wide = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048)
        inner = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048, offset=512)
        a: pl.Tile[[32, 16], pl.FP32, wide] = pl.tile.load(x, [0, 0], [32, 16])
        b: pl.Tile[[16, 16], pl.FP32, inner] = pl.tile.load(y, [0, 0], [16, 16])
        pl.tile.store(a, [0, 0], out1)
        pl.tile.store(b, [0, 0], out2)
""")
        with pytest.raises(
            ValueError,
            match=(
                r"Tiles 'a[^']*' \(bytes \[0, 2048\)\) and 'b[^']*' \(bytes \[512, 1536\)\)"
                r".*live at the same time"
            ),
        ):
            self._run_default_a5(program, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_allows_adjacent_disjoint_and_lifetime_separated_sub_offsets(self, planner):
        """Adjacent subviews ([0, 1024) + [1024, 2048)) and lifetime-separated overlap stay legal."""
        adjacent = pl.parse_program("""
import pypto.language as pl

@pl.program
class Adjacent:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        low = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048)
        high = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048, offset=1024)
        a: pl.Tile[[16, 16], pl.FP32, low] = pl.tile.load(x, [0, 0], [16, 16])
        b: pl.Tile[[16, 16], pl.FP32, high] = pl.tile.load(y, [0, 0], [16, 16])
        return pl.tile.store(pl.tile.add(a, b), [0, 0], out)
""")
        after = self._run_default_a5(adjacent, planner)
        memrefs = _tile_memrefs(after)
        a_mr = next(v for k, v in memrefs.items() if k == "a" or k.startswith("a__ssa_v"))
        b_mr = next(v for k, v in memrefs.items() if k == "b" or k.startswith("b__ssa_v"))
        assert _const_offset(b_mr) - _const_offset(a_mr) == 1024

        sequential = pl.parse_program("""
import pypto.language as pl

@pl.program
class SequentialOverlap:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out1: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        out2: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        low = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048)
        shifted = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048, offset=32)
        a: pl.Tile[[16, 16], pl.FP32, low] = pl.tile.load(x, [0, 0], [16, 16])
        pl.tile.store(a, [0, 0], out1)
        b: pl.Tile[[16, 16], pl.FP32, shifted] = pl.tile.load(y, [0, 0], [16, 16])
        pl.tile.store(b, [0, 0], out2)
""")
        self._run_default_a5(sequential, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize("shift", [0, 32, 512, 544, 1024])
    @pytest.mark.parametrize("late_view", [False, True])
    def test_live_slice_protects_only_its_bytes(self, planner, shift, late_view):
        """Moving a descriptor across a write cannot change which bytes the add needs."""
        view = "part = pl.tile.slice(full, [8, 16], [8, 0])"
        write = "second: pl.Tile[[8, 16], pl.FP32, sub] = pl.tile.load(y, [0, 0], [8, 16])"
        first_stmt, second_stmt = (write, view) if late_view else (view, write)
        program = pl.parse_program(f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], y: pl.Tensor[[8, 16], pl.FP32],
               out: pl.Out[pl.Tensor[[8, 16], pl.FP32]]):
        buf = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048)
        sub = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048, offset={shift})
        full: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        {first_stmt}
        {second_stmt}
        return pl.tile.store(pl.tile.add(part, second), [0, 0], out)
""")
        if shift < 1024 and shift + 512 > 512:
            with pytest.raises(ValueError, match=r"and 'second[^']*'.*live at the same time"):
                self._run_default_a5(program, planner)
        else:
            after = self._run_default_a5(program, planner)
            refs = _tile_memrefs(after)
            part = next(m for n, m in refs.items() if n.startswith("part"))
            second = next(m for n, m in refs.items() if n.startswith("second"))
            assert part.base_.same_as(second.base_)
            assert _const_offset(second) - _const_offset(part) == shift - 512

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_descriptor_reads_can_overlap_a_live_value(self, planner):
        """Opening a second read view does not overwrite the first view's storage."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[24, 16], pl.FP32]]):
                buf = pl.MemRef("buf", pl.Mem.Vec)
                full: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
                part = buf.tile([8, 16], pl.FP32, offset=512)
                out = pl.tile.store(part, [0, 0], out)
                return pl.tile.store(full, [8, 0], out)

        @pl.program
        class Expected:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[24, 16], pl.FP32]]):
                buf = pl.MemRef("buf", pl.Mem.Vec)
                sub = pl.MemRef("buf", pl.Mem.Vec, offset=512)
                full: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
                part: pl.Tile[[8, 16], pl.FP32, sub] = pl.tile.create(
                    [8, 16], pl.FP32, target_memory=pl.Mem.Vec
                )
                out = pl.tile.store(part, [0, 0], out)
                return pl.tile.store(full, [8, 0], out)

        after = self._run_default_a5(Before, planner)
        ir.assert_structural_equal(after, self._run_default_a5(Expected, planner))
        refs = _tile_memrefs(after)
        full = next(m for n, m in refs.items() if n.startswith("full"))
        part = next(m for n, m in refs.items() if n.startswith("part"))
        assert full.base_.same_as(part.base_)
        assert _const_offset(part) - _const_offset(full) == 512

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_loop_reads_an_outer_value_through_an_inner_view(self, planner):
        """A write after the last local read would clobber the next iteration's input."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                y: pl.Tensor[[8, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
            ):
                buf = pl.MemRef("buf", pl.Mem.Vec)
                upper = pl.MemRef("buf", pl.Mem.Vec, offset=512)
                full: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
                for i in pl.range(2):
                    part = pl.tile.slice(full, [8, 16], [8, 0])
                    out = pl.tile.store(part, [8 * i, 0], out)
                    next_tile: pl.Tile[[8, 16], pl.FP32, upper] = pl.tile.load(y, [0, 0], [8, 16])
                    out = pl.tile.store(next_tile, [16 + 8 * i, 0], out)
                return out

        with pytest.raises(ValueError, match=r"Tiles 'part[^']*'.*'next_tile[^']*'.*live at the same time"):
            self._run_default_a5(Before, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_last_loop_write_cannot_clobber_the_next_iteration(self, planner):
        """A loop backedge keeps the outer payload live even without an explicit yield."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
                buf = pl.MemRef(pl.Mem.Vec)
                full: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
                for i in pl.range(2):
                    part = pl.tile.slice(full, [8, 16], [8, 0])
                    pl.tile.store(part, [8 * i, 0], out)
                    dst = buf.tile([8, 16], pl.FP32, offset=512)
                    pl.tile.write(dst, [0, 0], pl.const(37.0, pl.FP32))

        with pytest.raises(ValueError, match=r"Tiles 'part[^']*'.*'dst[^']*'.*live at the same time"):
            self._run_default_a5(Before, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_write_through_descriptor_checks_other_readers(self, planner):
        """The actual update conflicts with full, even when dst itself lives longer."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                y: pl.Tensor[[8, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
            ):
                buf = pl.MemRef(pl.Mem.Vec)
                full: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
                dst = buf.tile([8, 16], pl.FP32, offset=512)
                patch = pl.tile.load(y, [0, 0], [8, 16])
                updated = pl.tile.assemble(dst, patch, [0, 0])
                out = pl.tile.store(updated, [0, 0], out)
                out = pl.tile.store(full, [8, 0], out)
                return pl.tile.store(dst, [24, 0], out)

        with pytest.raises(ValueError, match=r"Tiles 'full[^']*'.*'updated[^']*'.*live at the same time"):
            self._run_default_a5(Before, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_write_result_observes_the_updated_destination(self, planner):
        """The destination and result of a read-modify-write denote a single write."""

        before = pl.parse_program("""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec)
        dst: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        updated = pl.tile.write(dst, [0, 0], pl.const(37.0, pl.FP32))
        out = pl.tile.store(updated, [0, 0], out)
        return pl.tile.store(dst, [16, 0], out)
""")
        refs = _tile_memrefs(self._run_default_a5(before, planner))
        dst = next(m for n, m in refs.items() if n.startswith("dst"))
        updated = next(m for n, m in refs.items() if n.startswith("updated"))
        assert dst.base_.same_as(updated.base_)
        ir.assert_structural_equal(updated, dst)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_statement_write_checks_live_values_at_the_write(self, planner):
        """An unassigned tile.write still modifies payload through its destination."""

        @pl.program
        class Before:
            @pl.function(type=pl.FunctionType.AIV)
            def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[24, 16], pl.FP32]]):
                buf = pl.MemRef(pl.Mem.Vec)
                full: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
                dst = buf.tile([8, 16], pl.FP32, offset=512)
                pl.tile.write(dst, [0, 0], pl.const(37.0, pl.FP32))
                out = pl.tile.store(dst, [0, 0], out)
                return pl.tile.store(full, [8, 0], out)

        with pytest.raises(ValueError, match=r"Tiles 'full[^']*'.*'dst[^']*'.*live at the same time"):
            self._run_default_a5(Before, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_row_plus_one_padding_counts_toward_sub_offset_overlap(self, planner):
        """A [16, 16] BF16 RowPlusOne tile occupies 544 B, so offset 512 overlaps by 32 B."""
        overlap_src = """
import pypto.language as pl

@pl.program
class PaddedOverlap:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        y: pl.Tensor[[16, 16], pl.BF16],
        out1: pl.Out[pl.Tensor[[16, 16], pl.BF16]],
        out2: pl.Out[pl.Tensor[[16, 16], pl.BF16]],
    ):
        low = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048)
        high = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048, offset=SHIFT)
        a = low.tile(
            [16, 16],
            pl.BF16,
            view=pl.TileView(
                blayout=pl.TileLayout.col_major,
                slayout=pl.TileLayout.row_major,
                fractal=512,
                compact=pl.CompactMode.row_plus_one,
            ),
        )
        b: pl.Tile[[16, 16], pl.BF16, high] = pl.tile.load(y, [0, 0], [16, 16])
        pl.tile.store(a, [0, 0], out1)
        pl.tile.store(b, [0, 0], out2)
"""
        with pytest.raises(
            ValueError,
            match=(
                r"Tiles 'a[^']*' \(bytes \[0, 544\)\) and 'b[^']*' \(bytes \[512, 1024\)\)"
                r".*live at the same time"
            ),
        ):
            self._run_default_a5(pl.parse_program(overlap_src.replace("SHIFT", "512")), planner)
        # Offset 544 starts right after the 17th padded row (17 * 16 * 2 = 544 B).
        self._run_default_a5(pl.parse_program(overlap_src.replace("SHIFT", "544")), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_multislot_sub_offset_distinguishes_same_vs_different_slots(self, planner):
        """Different slots stay disjoint; overlapping sub-offsets inside one slot are rejected."""
        diff_slots = pl.parse_program("""
import pypto.language as pl

@pl.program
class DiffSlotSubOffset:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        ring_lo = pl.MemRef("ring", pl.Mem.Vec, slots=2, slot_bytes=2048)
        ring_hi = pl.MemRef("ring", pl.Mem.Vec, slots=2, slot_bytes=2048, offset=32)
        a: pl.Tile[[16, 16], pl.FP32, ring_lo[0]] = pl.tile.load(x, [0, 0], [16, 16])
        b: pl.Tile[[16, 16], pl.FP32, ring_hi[1]] = pl.tile.load(y, [0, 0], [16, 16])
        return pl.tile.store(pl.tile.add(a, b), [0, 0], out)
""")
        self._run_default_a5(diff_slots, planner)

        same_slot = pl.parse_program("""
import pypto.language as pl

@pl.program
class SameSlotSubOffset:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        ring_lo = pl.MemRef("ring", pl.Mem.Vec, slots=2, slot_bytes=2048)
        ring_hi = pl.MemRef("ring", pl.Mem.Vec, slots=2, slot_bytes=2048, offset=32)
        a: pl.Tile[[16, 16], pl.FP32, ring_lo[1]] = pl.tile.load(x, [0, 0], [16, 16])
        b: pl.Tile[[16, 16], pl.FP32, ring_hi[1]] = pl.tile.load(y, [0, 0], [16, 16])
        return pl.tile.store(pl.tile.add(a, b), [0, 0], out)
""")
        with pytest.raises(ValueError, match=r"Tiles 'a[^']*'.*'b[^']*'.*live at the same time"):
            self._run_default_a5(same_slot, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize("write_first", [False, True])
    def test_branch_may_overwrite_a_value_only_read_in_the_other_arm(self, planner, write_first):
        """Swapping the two arms cannot turn a mutually exclusive read into a conflict."""
        read = """part = pl.tile.slice(full, [8, 16], [8, 0])
            pl.tile.store(part, [0, 0], out)"""
        write = """other: pl.Tile[[8, 16], pl.FP32, upper] = pl.tile.load(y, [0, 0], [8, 16])
            pl.tile.store(other, [0, 0], out)"""
        first, second = (write, read) if write_first else (read, write)
        src = f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, cond: pl.Scalar[pl.BOOL], x: pl.Tensor[[16, 16], pl.FP32],
               y: pl.Tensor[[8, 16], pl.FP32], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        buf = pl.MemRef("buf", pl.Mem.Vec)
        upper = pl.MemRef("buf", pl.Mem.Vec, offset=512)
        full: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        if cond:
            {first}
        else:
            {second}
"""
        self._run_default_a5(pl.parse_program(src), planner)
        after_join = src + "        pl.tile.store(full, [0, 0], out)\n"
        with pytest.raises(ValueError, match=r"Tiles 'full[^']*'.*'other[^']*'.*live at the same time"):
            self._run_default_a5(pl.parse_program(after_join), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_mutually_exclusive_branches_allow_overlapping_sub_offsets_until_join(self, planner):
        """Opposite if/else arms may use overlapping sub-offsets; a post-join overlapping write fails."""
        branch_ok = pl.parse_program("""
import pypto.language as pl

@pl.program
class BranchSubOffsetOk:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        low = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048)
        high = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048, offset=32)
        if cond:
            a: pl.Tile[[16, 16], pl.FP32, low] = pl.tile.load(x, [0, 0], [16, 16])
            chosen = pl.yield_(a)
        else:
            b: pl.Tile[[16, 16], pl.FP32, high] = pl.tile.load(y, [0, 0], [16, 16])
            chosen = pl.yield_(b)
        return pl.tile.store(chosen, [0, 0], out)
""")
        self._run_default_a5(branch_ok, planner)

        branch_clobber = pl.parse_program("""
import pypto.language as pl

@pl.program
class BranchSubOffsetClobber:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out1: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        out2: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        low = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048)
        high = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048, offset=32)
        mid = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=2048, offset=512)
        if cond:
            a: pl.Tile[[16, 16], pl.FP32, low] = pl.tile.load(x, [0, 0], [16, 16])
            chosen = pl.yield_(a)
        else:
            b: pl.Tile[[16, 16], pl.FP32, high] = pl.tile.load(y, [0, 0], [16, 16])
            chosen = pl.yield_(b)
        clobber: pl.Tile[[16, 16], pl.FP32, mid] = pl.tile.load(x, [0, 0], [16, 16])
        pl.tile.store(clobber, [0, 0], out1)
        pl.tile.store(chosen, [0, 0], out2)
""")
        with pytest.raises(ValueError, match=r"and 'clobber[^']*'.*live at the same time"):
            self._run_default_a5(branch_clobber, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize("late_view", [False, True])
    @pytest.mark.parametrize("slot", [0, 1])
    def test_join_preserves_observed_declared_window(self, planner, late_view, slot):
        """A compiler-inserted copy must not change a later read through another handle."""
        helper = """
    @pl.function(type=pl.FunctionType.Inline)
    def get(self, buf: pl.MemRef) -> pl.Tile[[16, 16], pl.FP32]:
        return buf.tile([16, 16], pl.FP32)
"""
        observe = f"other = self.get(ring[{slot}])"
        source = f"""
import pypto.language as pl

@pl.program
class Before:
{helper}
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[32, 16], pl.FP32], cond: pl.Scalar[pl.BOOL],
               out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        a: pl.Tile[[16, 16], pl.FP32, ring[0]] = pl.tile.load(x, [0, 0], [16, 16])
        b: pl.Tile[[16, 16], pl.FP32, ring[1]] = pl.tile.load(x, [16, 0], [16, 16])
        {"" if late_view else observe}
        if cond:
            choice = pl.yield_(a)
        else:
            choice = pl.yield_(b)
        {observe if late_view else ""}
        out = pl.tile.store(other, [0, 0], out)
        return pl.tile.store(choice, [16, 0], out)
"""
        before = pl.parse_program(source)
        expected = pl.parse_program(
            source.replace("class Before:", "class Expected:")
            .replace(helper, "")
            .replace(observe, f"other = ring[{slot}].tile([16, 16], pl.FP32)")
        )
        after = self._run_default_a5(before, planner)
        ir.assert_structural_equal(after, self._run_default_a5(expected, planner))
        kernel = after.get_function("kernel")
        assert kernel is not None
        branch = next(s for s in ir.flatten_to_stmts(kernel.body) if isinstance(s, ir.IfStmt))
        tile = branch.return_vars[0].type
        assert isinstance(tile, ir.TileType) and tile.memref is not None
        result = tile.memref
        other = next(m for name, m in _tile_memrefs(after).items() if name.startswith("other"))
        # Only the then slot is a candidate copy destination. A read of the other
        # slot must not force an additional allocation.
        assert result.base_.same_as(other.base_) == (slot == 1)
        assert _const_offset(result) != _const_offset(other)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_pure_write_refreshes_descriptor_and_respects_branches(self, planner):
        """ArgEffect::Write ops refresh view descriptors along their path without masking real clobbers."""
        # Sequential reuse after a dead write and loop-hoisted descriptor reuse must pass.
        seq_ok = pl.parse_program("""
import pypto.language as pl

@pl.program
class SeqRefresh:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec)
        v = buf.tile([16, 16], pl.FP32)
        c: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        out = pl.tile.store(c, [0, 0], out)
        pl.tile.mark_remote_written(v)
        return pl.tile.store(v, [16, 0], out)
""")
        self._run_default_a5(seq_ok, planner)

        hoisted_ok = pl.parse_program("""
import pypto.language as pl

@pl.program
class HoistedLoopRefresh:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec)
        v = buf.tile([16, 16], pl.FP32)
        for i in pl.range(0, 4):
            pl.tile.mark_remote_written(v)
            out = pl.tile.store(v, [16, 0], out)
            c: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
            out = pl.tile.store(c, [0, 0], out)
        return out
""")
        self._run_default_a5(hoisted_ok, planner)

        extract_ok = pl.parse_program("""
import pypto.language as pl

@pl.program
class ExtractIntoRefresh:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP16], out: pl.Out[pl.Tensor[[16, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Left)
        v = buf.tile([16, 16], pl.FP16)
        m0: pl.Tile[[16, 16], pl.FP16, pl.Mem.Mat] = pl.tile.load(x, [0, 0], [16, 16])
        c: pl.Tile[[16, 16], pl.FP16, buf] = pl.tile.move(m0, target_memory=pl.Mem.Left)
        r0: pl.Tile[[16, 16], pl.FP16, pl.Mem.Right] = pl.tile.move(m0, target_memory=pl.Mem.Right)
        acc0: pl.Tile[[16, 16], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(c, r0)
        out = pl.tile.store(acc0, [0, 0], out)
        _u = pl.tile.extract_into(v, m0, 0, 0)
        acc1: pl.Tile[[16, 16], pl.FP32, pl.Mem.Acc] = pl.tile.matmul(v, r0)
        return pl.tile.store(acc1, [0, 0], out)
""")
        self._run_default_a5(extract_ok, planner)

        both_arms_ok = pl.parse_program("""
import pypto.language as pl

@pl.program
class BothArmsRefresh:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        v = buf.tile([16, 16], pl.FP32)
        c: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        out = pl.tile.store(c, [0, 0], out)
        if cond:
            pl.tile.mark_remote_written(v)
        else:
            d: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
            out = pl.tile.store(d, [0, 0], out)
            pl.tile.mark_remote_written(v)
        return pl.tile.store(v, [16, 0], out)
""")
        self._run_default_a5(both_arms_ok, planner)

        # Real clobbers (after refresh, one-arm-only refresh, or arm clobber after refresh) must fail.
        for bad_src in [
            """
import pypto.language as pl

@pl.program
class ClobberAfterRefresh:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec)
        v = buf.tile([16, 16], pl.FP32)
        pl.tile.mark_remote_written(v)
        c: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        out = pl.tile.store(c, [0, 0], out)
        return pl.tile.store(v, [16, 0], out)
""",
            """
import pypto.language as pl

@pl.program
class OneArmRefreshOnly:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        v = buf.tile([16, 16], pl.FP32)
        c: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        out = pl.tile.store(c, [0, 0], out)
        if cond:
            pl.tile.mark_remote_written(v)
        return pl.tile.store(v, [16, 0], out)
""",
            """
import pypto.language as pl

@pl.program
class ClobberAfterThenRefresh:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        v = buf.tile([16, 16], pl.FP32)
        if cond:
            pl.tile.mark_remote_written(v)
            clobber: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
            out = pl.tile.store(clobber, [0, 0], out)
        else:
            pl.tile.mark_remote_written(v)
        return pl.tile.store(v, [16, 0], out)
""",
        ]:
            with pytest.raises(ValueError, match=r"live at the same time"):
                self._run_default_a5(pl.parse_program(bad_src), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize("control", ["if cond", "for i in pl.range(4)", "for i in pl.range(n)"])
    def test_descriptor_observation_survives_control_flow(self, planner, control):
        """Skipping the body preserves the entry value. Executing it must restore the bytes."""
        source = f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, cond: pl.Scalar[pl.BOOL], n: pl.Scalar[pl.INDEX], x: pl.Tensor[[16, 16], pl.FP32],
               out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec)
        v = buf.tile([16, 16], pl.FP32)
        pl.tile.mark_remote_written(v)
        {control}:
            out = pl.tile.store(v, [16, 0], out)
            temp: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
            out = pl.tile.store(temp, [0, 0], out)
            pl.tile.mark_remote_written(v)
        return pl.tile.store(v, [16, 0], out)
"""
        after = self._run_default_a5(pl.parse_program(source), planner)
        assert len(_alloc_lines(after)) == 1
        # A real stale read remains illegal on either the backedge or the exit.
        stale = source.replace("            pl.tile.mark_remote_written(v)", "")
        with pytest.raises(ValueError, match="live at the same time"):
            self._run_default_a5(pl.parse_program(stale), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_nested_choices_preserve_entry_writes_per_range(self, planner):
        """Joining a skipped region keeps the incoming writer for every untouched byte."""
        count = 16
        offsets = range(0, 32 * count, 32)
        views = "\n".join(
            f"        v{i} = buf.tile([1, 8], pl.FP32, offset={offset})" for i, offset in enumerate(offsets)
        )
        seed = "\n".join(f"        pl.tile.mark_remote_written(v{i})" for i in range(count))
        guards = "\n".join("    " * (i + 2) + f"if depth > {i}:" for i in range(count))
        indent = "    " * (count + 2)
        refresh = "\n".join(f"{indent}pl.tile.mark_remote_written(v{i})" for i in range(count))
        source = f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, depth: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[1, 8], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec, slot_bytes={32 * count})
{views}
        other = buf.tile([1, 8], pl.FP32, offset=32)
{seed}
{guards}
{refresh}
        return pl.tile.store(v1, [0, 0], out)
"""
        self._run_default_a5(pl.parse_program(source), planner)
        # One path skips all refreshes. It must still expose a conflicting
        # entry write, without making the adjacent interval stale.
        stale = source.replace(guards, "        pl.tile.mark_remote_written(other)\n" + guards)
        with pytest.raises(ValueError, match="live at the same time"):
            self._run_default_a5(pl.parse_program(stale), planner)
        self._run_default_a5(pl.parse_program(stale.replace("store(v1,", "store(v0,")), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_backedge_checks_only_read_and_written_bytes(self, planner):
        """A rival write on one arm can reach the opposite arm only on a later iteration."""
        source = """
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, n: pl.Scalar[pl.INDEX], out: pl.Out[pl.Tensor[[8, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec, slot_bytes=1024)
        whole = buf.tile([16, 16], pl.FP32)
        other = buf.tile([8, 16], pl.FP32, offset=512)
        pl.tile.mark_remote_written(whole)
        for i in pl.range(2):
            if i < n:
                pl.tile.mark_remote_written(other)
            else:
                part = pl.tile.slice(whole, [8, 16], [0, 0])
                out = pl.tile.store(part, [0, 0], out)
        return out
"""
        self._run_default_a5(pl.parse_program(source), planner)
        stale = source.replace("[8, 16], [0, 0]", "[8, 16], [8, 0]")
        with pytest.raises(ValueError, match="live at the same time"):
            self._run_default_a5(pl.parse_program(stale), planner)
        self._run_default_a5(pl.parse_program(stale.replace("range(2)", "range(1)")), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_scaling_writes_in_exclusive_arms_keep_async_lifetimes(self, planner, ascend_backend):
        """TPUSH can still read its controls after leaving the branch that set them."""
        source = """
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(self, cond: pl.Scalar[pl.BOOL]):
        buf = pl.MemRef("ctrl", pl.Mem.Scaling, slot_bytes=512)
        high = pl.MemRef("ctrl", pl.Mem.Scaling, slot_bytes=512, offset=256)
        src = pl.tile.create([1, 32], pl.UINT64, target_memory=pl.Mem.Mat, flat_layout=True)
        if cond:
            a: pl.Tile[[1, 32], pl.UINT64, buf] = pl.tile.move(src, target_memory=pl.Mem.Scaling)
            pl.system.set_quant_vector(a)
        else:
            b: pl.Tile[[1, 32], pl.UINT64, high] = pl.tile.move(src, target_memory=pl.Mem.Scaling)
            pl.system.set_quant_vector(b)
"""
        with passes.PassContext([], memory_planner=planner):
            refs = _tile_memrefs(_run_memory_pipeline(pl.parse_program(source)))
            assert refs["a"].base_.same_as(refs["b"].base_)
            assert _const_offset(refs["b"]) - _const_offset(refs["a"]) == 256
            with pytest.raises(ValueError, match="live at the same time"):
                _run_memory_pipeline(pl.parse_program(source.replace("offset=256", "offset=0")))

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_refresh_and_later_overwrite_cover_different_bytes(self, planner):
        """After a full refresh only the subsequently overwritten half is stale."""
        source = """
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], cond: pl.Scalar[pl.BOOL],
               out: pl.Out[pl.Tensor[[24, 16], pl.FP32]]):
        buf = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=1024)
        high = pl.MemRef("buf", pl.Mem.Vec, slot_bytes=1024, offset=512)
        v = buf.tile([16, 16], pl.FP32)
        pl.tile.mark_remote_written(v)
        if cond:
            a: pl.Tile[[8, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [8, 16])
            out = pl.tile.store(a, [0, 0], out)
            pl.tile.mark_remote_written(v)
            b: pl.Tile[[8, 16], pl.FP32, high] = pl.tile.load(x, [8, 0], [8, 16])
            out = pl.tile.store(b, [8, 0], out)
        part = pl.tile.slice(v, [8, 16], [0, 0])
        return pl.tile.store(part, [16, 0], out)
"""
        after = self._run_default_a5(pl.parse_program(source), planner)
        refs = _tile_memrefs(after)
        part = next(ref for name, ref in refs.items() if name.startswith("part"))
        first = next(ref for name, ref in refs.items() if name.startswith("a__"))
        assert part.base_.same_as(first.base_) and _const_offset(part) == _const_offset(first)
        stale = source.replace("slice(v, [8, 16], [0, 0])", "slice(v, [8, 16], [8, 0])")
        with pytest.raises(ValueError, match="live at the same time"):
            self._run_default_a5(pl.parse_program(stale), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_loop_read_depends_only_on_unrefreshed_bytes(self, planner):
        """The next whole-tile read takes only its second half from the previous iteration."""
        source = """
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[8, 16], pl.FP32], out: pl.Out[pl.Tensor[[24, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec)
        v = buf.tile([16, 16], pl.FP32)
        pl.tile.mark_remote_written(v)
        for i in pl.range(2):
            first = pl.tile.slice(v, [8, 16], [0, 0])
            pl.tile.mark_remote_written(first)
            out = pl.tile.store(v, [0, 0], out)
            temp: pl.Tile[[8, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [8, 16])
            out = pl.tile.store(temp, [16, 0], out)
        return out
"""
        after = self._run_default_a5(pl.parse_program(source), planner)
        assert len(_alloc_lines(after)) == 1
        stale = source.replace("slice(v, [8, 16], [0, 0])", "slice(v, [8, 16], [8, 0])")
        with pytest.raises(ValueError, match="live at the same time"):
            self._run_default_a5(pl.parse_program(stale), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_refresh_must_reach_each_observing_backedge(self, planner):
        """A refresh after the inner loop is too late for its second iteration."""
        source = """
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec)
        v = buf.tile([16, 16], pl.FP32)
        pl.tile.mark_remote_written(v)
        for i in pl.range(3):
            for j in pl.range(2):
                view = pl.tile.slice(v, [8, 16], [8, 0])
                out = pl.tile.store(view, [16, 0], out)
                temp: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
                out = pl.tile.store(temp, [0, 0], out)
            pl.tile.mark_remote_written(v)
        return out
"""
        with pytest.raises(ValueError, match="live at the same time"):
            self._run_default_a5(pl.parse_program(source), planner)
        # A fresh descriptor observes the bytes present at this iteration's entry.
        # A slice of the original descriptor still needs the original payload.
        fresh = source.replace("pl.tile.slice(v, [8, 16], [8, 0])", "buf.tile([8, 16], pl.FP32, offset=512)")
        refresh = "            pl.tile.mark_remote_written(v)"
        one_trip = source.replace("range(2)", "range(1)")
        for valid in (fresh, one_trip, source.replace(refresh, "    " + refresh)):
            self._run_default_a5(pl.parse_program(valid), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_interleaved_multislot_agreeing_yield_slices(self, planner):
        """Agreeing overlapping yield copies across interleaved slots of one MemRef must pass."""
        program = pl.parse_program("""
import pypto.language as pl

@pl.program
class InterleavedMultiSlot:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x0: pl.Tensor[[16, 16], pl.FP32],
        x1: pl.Tensor[[16, 16], pl.FP32],
        y0: pl.Tensor[[16, 16], pl.FP32],
        y1: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        ring = pl.MemRef(pl.Mem.Vec, slots=2)
        if cond:
            a0: pl.Tile[[16, 16], pl.FP32, ring[0]] = pl.tile.load(x0, [0, 0], [16, 16])
            b0: pl.Tile[[16, 16], pl.FP32, ring[1]] = pl.tile.load(x1, [0, 0], [16, 16])
            s1 = pl.tile.slice(a0, [8, 16], [0, 0])
            s2 = pl.tile.slice(a0, [8, 16], [4, 0])
            t1 = pl.tile.slice(b0, [8, 16], [0, 0])
            t2 = pl.tile.slice(b0, [8, 16], [4, 0])
            r0, r1, r2, r3 = pl.yield_(s1, t1, s2, t2)
        else:
            a1: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(y0, [0, 0], [16, 16])
            b1: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tile.load(y1, [0, 0], [16, 16])
            s1 = pl.tile.slice(a1, [8, 16], [0, 0])
            s2 = pl.tile.slice(a1, [8, 16], [4, 0])
            t1 = pl.tile.slice(b1, [8, 16], [0, 0])
            t2 = pl.tile.slice(b1, [8, 16], [4, 0])
            r0, r1, r2, r3 = pl.yield_(s1, t1, s2, t2)
        out = pl.tile.store(r0, [0, 0], out)
        out = pl.tile.store(r1, [8, 0], out)
        out = pl.tile.store(r2, [16, 0], out)
        return pl.tile.store(r3, [24, 0], out)
""")
        self._run_default_a5(program, planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_reopened_accumulator_accepts_a_new_seed_per_outer_iteration(self, planner):
        """A fresh seed and later updates must use one declared accumulator without an Acc copy."""
        source = """
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def kernel(
        self, x: pl.Tensor[[16, 16], pl.BF16], y: pl.Tensor[[16, 16], pl.BF16],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ) -> pl.Tensor[[32, 16], pl.FP32]:
        for row in pl.range(2):
            scratch = pl.MemRef("scratch", pl.Mem.Acc)
            acc = scratch.tile([16, 16], pl.FP32)
            for k in pl.range(4):
                left = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                right = pl.tile.load(y, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
                if k == 0:
                    acc = pl.tile.matmul(left, right)
                else:
                    acc = pl.tile.matmul_acc(acc, left, right)
            out = pl.tile.store(acc, [row * 16, 0], out)
        return out
"""
        expected = source.replace(
            "acc = pl.tile.matmul(",
            "acc: pl.Tile[[16, 16], pl.FP32, scratch] = pl.tile.matmul(",
        )
        after = self._run_default_a5(pl.parse_program(source), planner)
        pinned = self._run_default_a5(pl.parse_program(expected), planner)
        ir.assert_structural_equal(without_call_memrefs(after), without_call_memrefs(pinned))

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    @pytest.mark.parametrize(("bounds", "earlier"), [("1, 8, 2", "step < 6"), ("7, 0, -2", "step > 0")])
    def test_forwarding_a_dead_carry_at_loop_exit_does_not_read_it(self, planner, bounds, earlier):
        """Only the last iteration may reuse the carry's bytes without updating the carry."""
        source = f"""
import pypto.language as pl

@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[24, 16], pl.FP32]],
        cond: pl.Scalar[pl.BOOL], n: pl.Scalar[pl.INDEX],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        acc: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        for i in pl.range({bounds}):
            step = i - 1
            if {earlier} or cond:
                acc: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.add(acc, acc)
                out = pl.tile.store(acc, [0, 0], out)
            else:
                part = buf.tile([8, 16], pl.FP32, offset=512)
                pl.tile.write(part, [0, 0], pl.const(1.0, pl.FP32))
                out = pl.tile.store(part, [16, 0], out)
        return out
"""
        after = self._run_default_a5(pl.parse_program(source), planner)
        assert len(_alloc_lines(after)) == 1
        # An inner exit can still be observed on the enclosing loop's backedge.
        body = source[source.index("        for i in ") : source.index("        return out")]
        nested = source.replace(body, "        for outer in pl.range(2):\n" + textwrap.indent(body, "    "))
        for stale in (
            nested,
            source.replace("return out", "return pl.tile.store(acc, [0, 0], out)"),
            source.replace(f"{earlier} or cond", "cond"),
            source.replace(f"pl.range({bounds})", "pl.range(n)"),
        ):
            with pytest.raises(ValueError, match="live at the same time"):
                self._run_default_a5(pl.parse_program(stale), planner)

    @pytest.mark.parametrize("planner", [passes.MemoryPlanner.PYPTO, passes.MemoryPlanner.DSA_RP])
    def test_loop_carried_accumulator_on_declared_memref(self, planner):
        """Legal loop-carried updates on a declared slot pass while real seed/carry clobbers fail."""
        for ok_src in [
            """
import pypto.language as pl

@pl.program
class PlainLoopAcc:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        acc: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        for i in pl.range(0, 4):
            tmp = pl.tile.load(y, [0, 0], [16, 16])
            acc = pl.tile.add(acc, tmp)
        return pl.tile.store(acc, [0, 0], out)
""",
            """
import pypto.language as pl

@pl.program
class ConditionalLoopAcc:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        cond: pl.Scalar[pl.BOOL],
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        acc: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        for i in pl.range(0, 4):
            if cond:
                tmp = pl.tile.load(y, [0, 0], [16, 16])
                acc = pl.tile.add(acc, tmp)
        return pl.tile.store(acc, [0, 0], out)
""",
            """
import pypto.language as pl

@pl.program
class WhileLoopAcc:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        seed: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        k0 = pl.const(0, pl.INDEX)
        for k, carry in pl.while_(init_values=(k0, seed)):
            pl.cond(k < 4)
            tmp = pl.tile.load(y, [0, 0], [16, 16])
            nxt: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.add(carry, tmp)
            _, final = pl.yield_(k + 1, nxt)
        return pl.tile.store(final, [0, 0], out)
""",
        ]:
            self._run_default_a5(pl.parse_program(ok_src), planner)

        for bad_src in [
            """
import pypto.language as pl

@pl.program
class ReadOldSeedAfterLoop:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        seed: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        for i, (carry,) in pl.range(0, 4, init_values=(seed,)):
            tmp = pl.tile.load(y, [0, 0], [16, 16])
            nxt: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.add(carry, tmp)
            final = pl.yield_(nxt)
        out = pl.tile.store(seed, [0, 0], out)
        return pl.tile.store(final, [16, 0], out)
""",
            """
import pypto.language as pl

@pl.program
class ReadOldSeedAfterBackedgeMove:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, x: pl.Tensor[[16, 16], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]):
        buf = pl.MemRef(pl.Mem.Vec)
        seed: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        for i, (carry,) in pl.range(0, 4, init_values=(seed,)):
            nxt = pl.tile.recip(carry)
            final = pl.yield_(nxt)
        out = pl.tile.store(seed, [0, 0], out)
        return pl.tile.store(final, [16, 0], out)
""",
            """
import pypto.language as pl

@pl.program
class ClobberCarryBeforeRead:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        seed: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        for i, (carry,) in pl.range(0, 4, init_values=(seed,)):
            tmp: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(y, [0, 0], [16, 16])
            nxt = pl.tile.add(carry, tmp)
            final = pl.yield_(nxt)
        return pl.tile.store(final, [0, 0], out)
""",
            """
import pypto.language as pl

@pl.program
class ClobberUnchangedCarry:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        x: pl.Tensor[[16, 16], pl.FP32],
        y: pl.Tensor[[16, 16], pl.FP32],
        out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
    ):
        buf = pl.MemRef(pl.Mem.Vec)
        seed: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(x, [0, 0], [16, 16])
        for i, (carry,) in pl.range(0, 4, init_values=(seed,)):
            junk: pl.Tile[[16, 16], pl.FP32, buf] = pl.tile.load(y, [0, 0], [16, 16])
            out = pl.tile.store(junk, [0, 0], out)
            final = pl.yield_(carry)
        return pl.tile.store(final, [16, 0], out)
""",
        ]:
            with pytest.raises(ValueError, match=r"live at the same time"):
                self._run_default_a5(pl.parse_program(bad_src), planner)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
