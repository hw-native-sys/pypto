# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Scalar GM cache consistency in the default lowering pipeline."""

from textwrap import indent

import pypto
import pypto.language as pl
import pytest
from pypto import ir


def _scalar_access_program(body: str) -> ir.Program:
    return pl.parse_program(
        """@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, a: pl.Tensor[[64], pl.INT32], out: pl.Tensor[[1], pl.INT32], i: pl.Scalar[pl.INDEX]):
"""
        + indent(body, "        "),
        filename="scalar_access.py",
    )


def test_scalar_stale_read_reports_source_and_fix(default_pass_manager):
    program = _scalar_access_program(
        "old = pl.read(a, i)\n"
        "updated = pl.write(a, i, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
        "pl.system.fence()\n"
        "pl.write(out, 0, pl.read(updated, i))"
    )
    with pytest.raises(pypto.Error, match="may read a stale value") as exc:
        default_pass_manager.run_passes(program)
    message = str(exc.value)
    for line in (5, 6, 8):  # cached read, bypass write, final cached read
        assert f"scalar_access.py:{line}:" in message
    assert "DCACHE_BYPASS" in message


def test_scalar_stale_read_reports_only_unmaintained_element(default_pass_manager):
    # Both elements have the same access history until the targeted invalidation.
    program = _scalar_access_program(
        "x = pl.read(a, 0)\n"
        "y = pl.read(a, 16)\n"
        "pl.write(a, 0, x + x, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
        "pl.write(a, 16, y + y, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
        "pl.system.cacheinvalid(a, [32], [0])\n"
        "pl.system.fence()\n"
        "pl.write(out, 0, pl.read(a, 0) + pl.read(a, 16))"
    )
    with pytest.raises(pypto.Error, match="may read a stale value") as exc:
        default_pass_manager.run_passes(program)
    for line in (6, 8, 11):
        assert f"scalar_access.py:{line}:" in str(exc.value)


@pytest.mark.parametrize(
    "body, stale",
    [
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "v = pl.reshape(a, [8, 8])\n"
            "pl.write(v, [0, 0], 7)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="tile-store-does-not-update-gm",
        ),
        pytest.param(
            "v = pl.reshape(a, [8, 8])\n"
            "old = pl.read(v, [0, 0])\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="tile-load-does-not-cache-gm",
        ),
        pytest.param(
            "while pl.read(a, 0) == 0:\n    pl.write(a, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)\n    break",
            False,
            id="no-back-edge-after-break",
        ),
        pytest.param(
            "cond = i > 0\n"
            "if cond:\n"
            "    old = pl.read(a, 0)\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "if cond:\n"
            "    pl.system.cacheinvalid(a, [1], [0])\n"
            "    pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="same-ssa-guard",
        ),
        pytest.param(
            "cond = i > 0\n"
            "if cond:\n"
            "    old = pl.read(a, 0)\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "if not cond:\n"
            "    pl.write(out, 0, pl.read(a, 0))",
            False,
            id="opposite-ssa-guards",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "if i > 0:\n"
            "    v = pl.tensor.view(a, [1], offsets=[0])\n"
            "else:\n"
            "    v = pl.tensor.view(a, [1], offsets=[0])\n"
            "pl.system.cacheinvalid(v, [1], [0])\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="same-window-in-both-branches",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    idx = i + 1\n"
            "    old = pl.read(a, idx)\n"
            "    pl.write(a, idx, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)",
            True,
            id="loop-local-invariant-index",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    idx = j + 1\n"
            "    old = pl.read(a, idx)\n"
            "    pl.write(a, idx, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)",
            False,
            id="loop-local-changing-index",
        ),
        pytest.param(
            "while pl.read(a, 0) == 0:\n"
            "    pl.write(a, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "    break\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="read-after-break",
        ),
        pytest.param(
            "cond = i > 0\n"
            "if cond:\n"
            "    old = pl.read(a, 0)\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "if i > 1:\n"
            "    pl.system.cacheinvalid(a, [1], [0])\n"
            "    pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="independent-guards",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "if i > 0:\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="join",
        ),
        pytest.param(
            "if i > 0:\n"
            "    pl.write(out, 0, pl.read(a, 0))\n"
            "else:\n"
            "    pl.write(a, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="mutually-exclusive",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    old = pl.read(a, 0)\n"
            "    a = pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "    pl.write(out, 0, pl.read(a, 0))",
            True,
            id="loop-carried-write",
        ),
        pytest.param(
            "while pl.read(a, 0) == 0:\n    a = pl.write(a, 0, 1, cache=pl.CachePolicy.DCACHE_BYPASS)",
            True,
            id="while-condition-after-write",
        ),
        pytest.param(
            "while pl.read(a, 0) == 0:\n    a = pl.write(a, 0, 1)",
            False,
            id="while-condition-after-cached-write",
        ),
        pytest.param(
            "if i > 0:\n"
            "    v = pl.tensor.view(a, [1], offsets=[16])\n"
            "else:\n"
            "    v = pl.tensor.view(a, [1], offsets=[0])\n"
            "old = pl.read(v, 0)\n"
            "updated = pl.write(v, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(updated, 0))",
            True,
            id="write-to-selected-window",
        ),
        pytest.param(
            "while i > 0:\n"
            "    old = pl.read(a, 0)\n"
            "    a = pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "    i = i - 1",
            True,
            id="while-back-edge",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "for j in pl.range(i):\n"
            "    if j > 0:\n"
            "        a = pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="after-loop-with-conditional-write",
        ),
        pytest.param(
            "v = pl.tensor.view(a, [8], offsets=[16])\n"
            "old = pl.read(a, 17)\n"
            "v = pl.write(v, 1, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(v, 1))",
            True,
            id="window-write-alias",
        ),
        pytest.param(
            "v = pl.tensor.view(a, [8], offsets=[16])\n"
            "old = pl.read(a, 1)\n"
            "v = pl.write(v, 1, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 1))",
            False,
            id="window-at-different-offset",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.cacheinvalid(a, [1], [0])\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="invalidation-without-fence",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            False,
            id="final-read-bypasses-cache",
        ),
        pytest.param(
            "old = pl.read(a, 15)\n"
            "pl.write(a, 15, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.cacheinvalid(a, [1], [16])\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 15))",
            True,
            id="adjacent-elements-across-line-boundary",
        ),
        pytest.param(
            "old = pl.read(a, i)\n"
            "pl.write(a, i, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.cacheinvalid(out, [1], [0])\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, i))",
            True,
            id="invalidated-other-tensor",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    old = pl.read(a, 0)\n"
            "    pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)",
            True,
            id="loop-back-edge",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    old = pl.read(a, j)\n"
            "    pl.write(a, j, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)",
            False,
            id="changing-element-at-loop-back-edge",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 1, old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="different-element-on-same-line",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.system.cacheinvalid(a, [1], [48])\n"
            "pl.system.fence()\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="maintained-another-cache-line",
        ),
    ],
)
def test_scalar_stale_read_paths(body, stale, default_pass_manager):
    program = _scalar_access_program(body)
    if stale:
        with pytest.raises(pypto.Error, match="may read a stale value"):
            default_pass_manager.run_passes(program)
    else:
        assert default_pass_manager.run_passes(program)["kernel"] is not None


@pytest.mark.parametrize(
    "invalidation",
    [
        "pl.system.cacheinvalid(a, [1], [i])",
        "pl.system.cacheinvalid()",
        "v = pl.tensor.view(a, [1], offsets=[i])\npl.system.cacheinvalid(v, [1], [0])",
    ],
    ids=["element", "whole-cache", "window-alias"],
)
def test_scalar_stale_read_after_cache_maintenance(invalidation, default_pass_manager):
    program = _scalar_access_program(
        "old = pl.read(a, i)\n"
        f"{invalidation}\n"
        "pl.system.fence()\n"
        "pl.write(a, i, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
        "pl.system.fence()\n"
        "pl.write(out, 0, pl.read(a, i))"
    )
    assert default_pass_manager.run_passes(program)["kernel"] is not None


def test_scalar_stale_read_nested_dynamic_windows(default_pass_manager):
    # Each level extends the same dynamic byte displacement. The last read
    # must still find the deepest write when many addresses share a history.
    lines = []
    parent = "a"
    for depth in range(32):
        view = f"v{depth}"
        lines.extend(
            [
                f"{view} = pl.tensor.view({parent}, [{63 - depth}], offsets=[i])",
                f"old{depth} = pl.read({view}, 0)",
                f"pl.write({view}, 0, old{depth} + old{depth}, cache=pl.CachePolicy.DCACHE_BYPASS)",
            ]
        )
        parent = view
    lines.append(f"pl.write(out, 0, pl.read({parent}, 0))")
    with pytest.raises(pypto.Error, match="may read a stale value") as exc:
        default_pass_manager.run_passes(_scalar_access_program("\n".join(lines)))
    assert f"scalar_access.py:{len(lines) + 3}:" in str(exc.value)


def test_dirty_cached_write_then_bypass_read_reports_source_and_fix(default_pass_manager):
    program = _scalar_access_program(
        "updated = pl.write(a, i, 42)\n"
        "pl.system.fence()\n"
        "pl.write(out, 0, pl.read(updated, i, cache=pl.CachePolicy.DCACHE_BYPASS))"
    )
    with pytest.raises(pypto.Error, match="may read a stale GM value") as exc:
        default_pass_manager.run_passes(program)
    message = str(exc.value)
    for line in (5, 7):  # dirty cached write, bypass read
        assert f"scalar_access.py:{line}:" in message
    assert "DCACHE_BYPASS" in message


def test_dirty_cached_write_then_bypass_write_reports_source_and_fix(default_pass_manager):
    program = _scalar_access_program(
        "updated = pl.write(a, i, 11)\n"
        "pl.system.fence()\n"
        "pl.write(updated, i, 22, cache=pl.CachePolicy.DCACHE_BYPASS)"
    )
    with pytest.raises(pypto.Error, match="may be overwritten by a dirty DCache writeback") as exc:
        default_pass_manager.run_passes(program)
    message = str(exc.value)
    for line in (5, 7):  # dirty cached write, bypass write
        assert f"scalar_access.py:{line}:" in message
    assert "DCACHE_BYPASS" in message


def test_dirty_cached_write_reports_only_unmaintained_element(default_pass_manager):
    program = _scalar_access_program(
        "pl.write(a, 0, 11)\n"
        "pl.write(a, 16, 22)\n"
        "pl.system.cacheinvalid(a, [1], [0])\n"
        "pl.system.fence()\n"
        "pl.write(a, 0, 33, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
        "pl.write(a, 16, 44, cache=pl.CachePolicy.DCACHE_BYPASS)"
    )
    with pytest.raises(pypto.Error, match="may be overwritten by a dirty DCache writeback") as exc:
        default_pass_manager.run_passes(program)
    message = str(exc.value)
    for line in (6, 10):  # cached write to a[16], bypass write to a[16]
        assert f"scalar_access.py:{line}:" in message


@pytest.mark.parametrize(
    "body, pattern",
    [
        pytest.param(
            "pl.write(a, 0, 11)\npl.write(a, 0, 22, cache=pl.CachePolicy.DCACHE_BYPASS)",
            "may be overwritten by a dirty DCache writeback",
            id="cached-write-then-bypass-write",
        ),
        pytest.param(
            "pl.write(a, 0, 42)\npl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="cached-write-then-bypass-read",
        ),
        pytest.param(
            "pl.write(a, 0, 42)\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="cached-write-fence-only-then-bypass-read",
        ),
        pytest.param(
            "pl.write(a, 0, 11)\n"
            "pl.system.cacheinvalid(a, [1], [0])\n"
            "pl.write(a, 0, 22, cache=pl.CachePolicy.DCACHE_BYPASS)",
            "may be overwritten by a dirty DCache writeback",
            id="cached-write-cmo-without-fence-then-bypass-write",
        ),
        pytest.param(
            "pl.write(a, 0, 42)\n"
            "pl.system.cacheinvalid(a, [1], [0])\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="cached-write-cmo-without-fence-then-bypass-read",
        ),
        pytest.param(
            "pl.write(a, 0, 42)\n"
            "pl.system.cacheinvalid(a, [1], [16])\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="cached-write-wrong-offset-cmo-then-bypass-read",
        ),
        pytest.param(
            "pl.write(a, i, 11)\n"
            "pl.system.cacheinvalid(out, [1], [0])\n"
            "pl.system.fence()\n"
            "pl.write(a, i, 22, cache=pl.CachePolicy.DCACHE_BYPASS)",
            "may be overwritten by a dirty DCache writeback",
            id="cached-write-wrong-tensor-cmo-then-bypass-write",
        ),
        pytest.param(
            "pl.write(a, 0, 42)\n"
            "pl.system.cacheinvalid(comm_acquire=True)\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="cached-write-tagged-acquire-does-not-clean",
        ),
        pytest.param(
            "pl.write(a, 0, 42)\n"
            "pl.write(out, 0, pl.read(a, 0))\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="cached-read-does-not-clean-dirty-line",
        ),
        pytest.param(
            "pl.write(a, 0, 42)\n"
            "pl.system.cacheinvalid(a, [1], [0])\n"
            "pl.write(out, 0, pl.read(a, 0))\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="cached-read-before-fence-preserves-dirty",
        ),
        pytest.param(
            "v = pl.tensor.view(a, [8], offsets=[16])\n"
            "pl.write(v, 1, 42)\n"
            "pl.write(out, 0, pl.read(a, 17, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="cached-write-view-then-bypass-read-parent",
        ),
        pytest.param(
            "v = pl.tensor.view(a, [8], offsets=[16])\n"
            "pl.write(a, 17, 11)\n"
            "pl.write(v, 1, 22, cache=pl.CachePolicy.DCACHE_BYPASS)",
            "may be overwritten by a dirty DCache writeback",
            id="cached-write-parent-then-bypass-write-view",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(a, 0, 7)\n"
            "pl.write(a, 0, 8, cache=pl.CachePolicy.DCACHE_BYPASS)",
            "may be overwritten by a dirty DCache writeback",
            id="stale-refreshed-by-cached-write-then-bypass-write",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(a, 0, 7)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            None,
            id="stale-refreshed-by-cached-write-then-cached-read-ok",
        ),
        # Deliberate exact-address scope boundary: distinct elements on the same line
        # are not rejected by this exact-address checker (not an endorsement of sharing a line).
        pytest.param(
            "pl.write(a, 0, 11)\n"
            "pl.write(a, 1, 22, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 1, cache=pl.CachePolicy.DCACHE_BYPASS))",
            None,
            id="different-elements-no-exact-address-error",
        ),
        pytest.param(
            "if i > 0:\n"
            "    pl.write(a, 0, 11)\n"
            "else:\n"
            "    pl.write(a, 0, 22, cache=pl.CachePolicy.DCACHE_BYPASS)",
            None,
            id="mutually-exclusive-dirty-and-bypass",
        ),
        pytest.param(
            "cond = i > 0\n"
            "if cond:\n"
            "    pl.write(a, 0, 42)\n"
            "if not cond:\n"
            "    pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            None,
            id="opposite-ssa-guards-dirty-and-bypass",
        ),
        pytest.param(
            "for j in pl.range(0):\n"
            "    pl.write(a, 0, 42)\n"
            "    pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            None,
            id="zero-trip-loop-skipped",
        ),
        pytest.param(
            "for j in pl.range(1):\n"
            "    pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))\n"
            "    pl.write(a, 0, 42)",
            None,
            id="one-trip-loop-no-back-edge",
        ),
        pytest.param(
            "for j in pl.range(2):\n"
            "    pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))\n"
            "    pl.write(a, 0, 42)",
            "may read a stale GM value",
            id="two-trip-loop-back-edge-dirty-bypass-read",
        ),
        pytest.param(
            "for j in pl.range(i):\n"
            "    pl.write(a, 0, 22, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "    pl.write(a, 0, 11)",
            "may be overwritten by a dirty DCache writeback",
            id="dynamic-trip-loop-back-edge-dirty-bypass-write",
        ),
        pytest.param(
            "for j in pl.range(i):\n"
            "    pl.write(out, 0, pl.read(a, j, cache=pl.CachePolicy.DCACHE_BYPASS))\n"
            "    pl.write(a, j, 42)",
            None,
            id="dynamic-trip-loop-varying-index-ok",
        ),
        pytest.param(
            "for j in pl.range(i):\n"
            "    if j == 0:\n"
            "        pl.write(a, 0, 11)\n"
            "    if j == 1:\n"
            "        pl.system.cacheinvalid(a, [1], [0])\n"
            "    if j == 2:\n"
            "        pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="dynamic-loop-multi-step-state-closure",
        ),
        pytest.param(
            "if i > 0:\n"
            "    pl.write(a, 0, 11)\n"
            "    return\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            None,
            id="early-return-on-dirty-branch-does-not-reach-bypass",
        ),
        pytest.param(
            "pl.write(a, 0, 11)\n"
            "pl.system.syncall()\n"
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            None,
            id="syncall-auto-publish-cleans-dirty-before-bypass-read",
        ),
        pytest.param(
            "pl.write(a, 0, 11)\npl.system.syncall()\npl.write(a, 0, 22, cache=pl.CachePolicy.DCACHE_BYPASS)",
            None,
            id="syncall-auto-publish-cleans-dirty-before-bypass-write",
        ),
        pytest.param(
            "pl.write(a, 0, 0)\nwhile pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS) == 0:\n    break",
            "may read a stale GM value",
            id="while-bypass-poll-after-cached-write",
        ),
    ],
)
def test_dirty_cached_write_bypass_paths(body, pattern, default_pass_manager):
    program = _scalar_access_program(body)
    if pattern is not None:
        with pytest.raises(pypto.Error, match=pattern):
            default_pass_manager.run_passes(program)
    else:
        assert default_pass_manager.run_passes(program)["kernel"] is not None


@pytest.mark.parametrize(
    "invalidation",
    [
        "pl.system.cacheinvalid(a, [1], [i])",
        "pl.system.cacheinvalid()",
        "v = pl.tensor.view(a, [1], offsets=[i])\npl.system.cacheinvalid(v, [1], [0])",
    ],
    ids=["element", "whole-cache", "window-alias"],
)
@pytest.mark.parametrize(
    "followup",
    [
        "pl.write(out, 0, pl.read(a, i, cache=pl.CachePolicy.DCACHE_BYPASS))",
        "pl.write(a, i, 22, cache=pl.CachePolicy.DCACHE_BYPASS)",
    ],
    ids=["bypass-read", "bypass-write"],
)
def test_dirty_cached_write_after_cache_maintenance(invalidation, followup, default_pass_manager):
    program = _scalar_access_program(f"pl.write(a, i, 11)\n{invalidation}\npl.system.fence()\n{followup}")
    assert default_pass_manager.run_passes(program)["kernel"] is not None


@pytest.mark.parametrize("consumer_lane", [0, 1], ids=["same-lane", "different-lane"])
@pytest.mark.parametrize(
    "action, pattern",
    [
        pytest.param(
            "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))",
            "may read a stale GM value",
            id="bypass-read",
        ),
        pytest.param(
            "pl.write(a, 0, 22, cache=pl.CachePolicy.DCACHE_BYPASS)",
            "may be overwritten by a dirty DCache writeback",
            id="bypass-write",
        ),
    ],
)
def test_dirty_cached_write_across_split_aiv_scopes(consumer_lane, action, pattern, default_pass_manager):
    program = pl.parse_program(
        f"""@pl.program
class Before:
    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, a: pl.Tensor[[1], pl.INT32], out: pl.Tensor[[1], pl.INT32]):
        with pl.at(level=pl.Level.CORE_GROUP, name_hint="scalar"):
            for first in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                if first == 0:
                    pl.write(a, 0, 11)
            for second in pl.split_aiv(2, mode=pl.SplitMode.NONE):
                if second == {consumer_lane}:
                    {action}
""",
        filename="split_aiv_dirty.py",
    )
    if consumer_lane == 0:
        with pytest.raises(pypto.Error, match=pattern):
            default_pass_manager.run_passes(program)
    else:
        assert default_pass_manager.run_passes(program)["scalar"].func_type == ir.FunctionType.AIV


def test_dirty_cached_write_nested_dynamic_windows(default_pass_manager):
    lines = []
    parent = "a"
    for depth in range(32):
        view = f"v{depth}"
        lines.extend(
            [
                f"{view} = pl.tensor.view({parent}, [{63 - depth}], offsets=[i])",
                f"pl.write({view}, 0, 11)",
            ]
        )
        parent = view
    lines.append(f"pl.write(out, 0, pl.read({parent}, 0, cache=pl.CachePolicy.DCACHE_BYPASS))")
    with pytest.raises(pypto.Error, match="may read a stale GM value") as exc:
        default_pass_manager.run_passes(_scalar_access_program("\n".join(lines)))
    assert f"scalar_access.py:{len(lines) + 3}:" in str(exc.value)


def test_dirty_cached_write_between_cmo_and_fence_updates_witness(default_pass_manager):
    program = _scalar_access_program(
        "pl.write(a, 0, 11)\n"
        "pl.system.cacheinvalid(a, [1], [0])\n"
        "pl.write(a, 0, 22)\n"
        "pl.system.fence()\n"
        "pl.write(out, 0, pl.read(a, 0, cache=pl.CachePolicy.DCACHE_BYPASS))"
    )
    with pytest.raises(pypto.Error, match="may read a stale GM value") as exc:
        default_pass_manager.run_passes(program)
    message = str(exc.value)
    for line in (7, 9):  # second cached write (re-dirties line), bypass read
        assert f"scalar_access.py:{line}:" in message


def test_dirty_cached_write_returned_via_bypass_write_is_diagnosed(default_pass_manager):
    program = pl.parse_program(
        """@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(self, a: pl.InOut[pl.Tensor[[64], pl.INT32]]) -> pl.Tensor[[64], pl.INT32]:
        a = pl.write(a, 0, 11)
        return pl.write(a, 0, 22, cache=pl.CachePolicy.DCACHE_BYPASS)
""",
        filename="return_dirty.py",
    )
    with pytest.raises(pypto.Error, match="may be overwritten by a dirty DCache writeback") as exc:
        default_pass_manager.run_passes(program)
    for line in (5, 6):
        assert f"return_dirty.py:{line}:" in str(exc.value)


@pytest.mark.parametrize(
    "body, stale",
    [
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="straight-line-syncall-clears-stale-via-fence-and-acquire",
        ),
        pytest.param(
            "for step in pl.range(4):\n"
            "    if i == 0:\n"
            "        pl.write(a, 0, pl.cast(step, pl.INT32), cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "    pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "    v = pl.read(a, 0)\n"
            "    pl.write(out, 0, v, cache=pl.CachePolicy.DCACHE_BYPASS)",
            False,
            id="broadcast-loop-syncall-bypass-write-then-cached-read",
        ),
        pytest.param(
            "for step in pl.range(i):\n"
            "    if i > 0:\n"
            "        pl.write(a, 0, pl.cast(step, pl.INT32), cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "    pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "    v = pl.read(a, 0)\n"
            "    pl.write(out, 0, v, cache=pl.CachePolicy.DCACHE_BYPASS)",
            False,
            id="dynamic-broadcast-loop-syncall",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.system.cacheinvalid()\n"
            "pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="fence-then-cacheinvalid-then-syncall",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "pl.system.cacheinvalid(a, [1], [0])\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="syncall-then-region-cacheinvalid-stays-monotone",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.system.cacheinvalid(a, [1], [0])\n"
            "pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="fence-region-cacheinvalid-syncall-then-fence-stays-monotone",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.system.cacheinvalid(a, [1], [0])\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            False,
            id="fence-then-region-cacheinvalid-then-fence",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.system.cacheinvalid()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="fence-then-bare-whole-cacheinvalid-without-syncall-still-rejected",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.system.cacheinvalid(a, [1], [0])\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="fence-then-bare-region-cacheinvalid-without-syncall-still-rejected",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="unfenced-bypass-write-after-syncall-still-rejected",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="fenced-bypass-write-after-syncall-cannot-piggyback-earlier-acquire",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "if i > 0:\n"
            "    pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="conditional-syncall-still-rejected-on-skip-path",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.syncall(core_type=pl.KernelType.AIV)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="second-unfenced-bypass-write-after-syncall-still-rejected",
        ),
        pytest.param(
            "old = pl.read(a, 0)\n"
            "pl.write(a, 0, old + old, cache=pl.CachePolicy.DCACHE_BYPASS)\n"
            "pl.system.fence()\n"
            "pl.system.cacheinvalid(a, [1], [16])\n"
            "pl.system.fence()\n"
            "pl.write(out, 0, pl.read(a, 0))",
            True,
            id="fence-then-wrong-offset-cacheinvalid-then-fence-still-rejected",
        ),
    ],
)
def test_scalar_stale_read_with_syncall(body, stale, default_pass_manager):
    program = _scalar_access_program(body)
    if stale:
        with pytest.raises(pypto.Error, match="may read a stale value"):
            default_pass_manager.run_passes(program)
    else:
        assert default_pass_manager.run_passes(program)["kernel"] is not None


def test_scalar_stale_read_soft_syncall_broadcast_loop(default_pass_manager):
    program = pl.parse_program(
        """@pl.program
class Program:
    @pl.function(type=pl.FunctionType.AIV)
    def kernel(
        self,
        flags: pl.InOut[pl.Tensor[[8], pl.INT32]],
        ws: pl.InOut[pl.Tensor[[16], pl.INT32]],
        out: pl.Out[pl.Tensor[[4], pl.INT32]],
    ):
        bid = pl.tile.get_block_idx()
        for step in pl.range(4):
            if bid == 0:
                pl.write(flags, [0], pl.cast(step, pl.INT32), cache=pl.CachePolicy.DCACHE_BYPASS)
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT,
                gm_workspace=ws,
                used_cores=8,
                core_type=pl.KernelType.AIV,
            )
            v = pl.read(flags, [0])
            pl.write(out, [step], v, cache=pl.CachePolicy.DCACHE_BYPASS)
""",
        filename="soft_syncall_broadcast.py",
    )
    assert default_pass_manager.run_passes(program)["kernel"] is not None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
