# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host reference vectors for RFC 4023. No PyPTO build or hardware is involved.

The packet pitch and loop order follow routed_expert.py at pypto-lib cccaa223.
These tests check the acceptance oracle before using it on compiler/device results.
"""

from collections import Counter, defaultdict
from random import Random
from typing import NamedTuple

import pytest

_PACKET_BYTES = 40 * 1024
_ROUNDS = 5120 // (4 * 128)
# Explicit BF16 origins from the two writer branches, indexed by lane, bank and packet.
_WRITER_COLS = (((0, 160), (320, 480)), ((640, 800), (960, 1120)))


def _packet(width: int, generation: int, slot: int) -> bytes:
    # Distinct, repeatable byte patterns also distinguish columns 0 and 256.
    return Random(8 * generation + slot).randbytes(128 * width)


def _insert(l1: bytearray, bf16_col: int, payload: bytes, width: int) -> None:
    # An NZ panel spans 16 BF16 columns. UB padding is excluded from the Mat payload.
    for col in range(0, width // 2, 16):
        block = (bf16_col + col) // 16
        for row in range(128):
            dst = (block * 128 + row) * 32
            src = row * width + col * 2
            l1[dst : dst + 32] = payload[src : src + 32]


def _extract(l1: bytearray, fp8_col: int, first_row: int, width: int) -> bytes:
    # Read a 64-row L0B slice as 16x32 FP8 fractals, then compare in logical row order.
    result = bytearray()
    for row in range(first_row, first_row + 64):
        for col in range(fp8_col, fp8_col + width, 32):
            fractal = col // 32 * 8 + row // 16
            start = fractal * 512 + row % 16 * 32
            result.extend(l1[start : start + 32])
    return bytes(result)


@pytest.mark.parametrize("width", [64, 128, 256, 320])
def test_w13_shared_bytes(width: int) -> None:
    """H1. Fill every slot before reading so a bad pitch corrupts a neighboring packet."""
    l1 = bytearray([0xCD]) * (320 * 1024)
    for generation in range(_ROUNDS):
        packets = [_packet(width, generation, i) for i in range(8)]
        for lane in range(2):
            for bank in range(2):
                for packet, col in enumerate(_WRITER_COLS[lane][bank]):
                    _insert(l1, col, packets[lane * 4 + bank * 2 + packet], width)
        assert len(l1) == 320 * 1024
        for slot, payload in enumerate(packets):
            fp8_col = slot * 320
            for row in (0, 64):
                actual = _extract(l1, fp8_col, row, width)
                assert actual == payload[row * width : (row + 64) * width], (generation, slot, row)
            gap = l1[slot * _PACKET_BYTES + 128 * width : (slot + 1) * _PACKET_BYTES]
            assert gap == bytes([0xCD]) * (_PACKET_BYTES - 128 * width)


@pytest.mark.parametrize("width", [64, 128, 256])
def test_w13_detect_packed_narrow_packet(width: int) -> None:
    """H1. Wrongly packing packet 1 after packet 0 corrupts the gap and the first extract."""
    l1 = bytearray([0xCD]) * (320 * 1024)
    payload = _packet(width, 0, 1)
    _insert(l1, width // 2, payload, width)
    gap = l1[128 * width : _PACKET_BYTES]
    assert gap != bytes([0xCD]) * len(gap)
    assert _extract(l1, 320, 0, width) != payload[: 64 * width]


class _Step(NamedTuple):
    op: str
    lane: int
    bank: int
    generation: int
    value: int  # Event ID, packet index or extract index.


def _panel(first: int) -> list[_Step]:
    """One possible completion order. Cube always extracts Gate before Up per slice."""
    steps: list[_Step] = []

    def fill(lane: int, bank: int, gen: int) -> None:
        if gen:
            steps.append(_Step("reuse", lane, bank, gen, 6 + bank))
        for packet in range(2):
            steps.append(_Step("insert", lane, bank, gen, packet))
        steps.append(_Step("ready", lane, bank, gen, 4 + bank))

    fill(first, 0, 0)
    if first == 1:
        fill(0, 0, 0)
    for gen in range(_ROUNDS):
        for bank in range(2):
            for part in range(4):
                for lane in range(2):
                    event = 16 * lane + bank
                    if part == 0:
                        if first == 0 and lane == 1 and gen == bank == 0:
                            fill(1, 0, 0)  # Gate has already reached L0B.
                        steps.append(_Step("wait", lane, bank, gen, 4 + event))
                    steps.append(_Step("extract", lane, bank, gen, part))
                    if gen == bank == part == 0:
                        fill(lane, 1, 0)  # Prefetch the alternate bank.
                    if part == 3:
                        steps.append(_Step("free", lane, bank, gen, 6 + event))
                        if gen + 1 < _ROUNDS:
                            fill(lane, bank, gen + 1)  # Gate can refill before Up's last read.
    for lane in range(2):
        for bank in range(2):
            steps.append(_Step("drain", lane, bank, _ROUNDS - 1, 6 + bank))
    return steps


def _check_panel(steps: list[_Step]) -> None:
    by_bank: dict[tuple[int, int], list[_Step]] = defaultdict(list)
    for step in steps:
        by_bank[step.lane, step.bank].append(step)
    assert set(by_bank) == {(0, 0), (0, 1), (1, 0), (1, 1)}
    # Pin physical IDs independently of the generator's event arithmetic.
    for key, (ready, free) in {
        (0, 0): (4, 6),
        (0, 1): (5, 7),
        (1, 0): (20, 22),
        (1, 1): (21, 23),
    }.items():
        expected = []
        for gen in range(_ROUNDS):
            if gen:
                expected.append(("reuse", gen, free % 16))
            expected.extend([("insert", gen, 0), ("insert", gen, 1)])
            expected.extend([("ready", gen, ready % 16), ("wait", gen, ready)])
            expected.extend(("extract", gen, i) for i in range(4))
            expected.append(("free", gen, free))
        expected.append(("drain", _ROUNDS - 1, free % 16))
        assert [(s.op, s.generation, s.value) for s in by_bank[key]] == expected, key


@pytest.mark.parametrize("first", [0, 1], ids=["gate-first", "up-first"])
def test_w13_skew_and_wraparound(first: int) -> None:
    """H2. Check independently recycled banks and all 20 pairs per lane."""
    steps = _panel(first)
    _check_panel(steps)
    assert Counter(s.op for s in steps) == {
        "insert": 80,
        "ready": 40,
        "wait": 40,
        "extract": 160,
        "free": 40,
        "reuse": 36,
        "drain": 4,
    }
    assert [s.lane for s in steps if s.op == "extract"] == [0, 1] * 80
    gate_read = steps.index(_Step("extract", 0, 0, 0, 0))
    up_ready = steps.index(_Step("ready", 1, 0, 0, 4))
    assert (gate_read < up_ready) == (first == 0)
    assert steps.index(_Step("insert", 0, 0, 1, 0)) < steps.index(_Step("extract", 1, 0, 0, 3))


@pytest.mark.parametrize("fault", ["ready", "free", "wait", "reuse", "lane", "drain"])
def test_w13_reject_broken_protocol(fault: str) -> None:
    """H3. A balanced event count alone would miss premature publication and release."""
    steps = _panel(0)
    target = "wait" if fault == "lane" else fault
    index = next(i for i, step in enumerate(steps) if step.op == target and step.lane == 1)
    if fault in ("ready", "free"):
        steps[index - 1], steps[index] = steps[index], steps[index - 1]
    elif fault == "lane":
        steps[index] = steps[index]._replace(value=4)
    else:
        del steps[index]
    with pytest.raises(AssertionError):
        _check_panel(steps)


@pytest.mark.parametrize(
    ("bases", "conflicts"),
    [((0,), set()), ((0, 2), set()), ((2, 4), {4, 5, 20, 21}), ((6,), {6, 7, 22, 23}), ((14,), {14, 30})],
)
def test_w13_result_fifo_event_vectors(bases: tuple[int, ...], conflicts: set[int]) -> None:
    """H3. Use example resolved flag bases for one or two unidirectional result pipes."""
    manual = {4, 5, 6, 7, 14, 20, 21, 22, 23, 30}
    fifo = {base + offset for base in bases for offset in (0, 1, 16, 17)}
    assert fifo & manual == conflicts


@pytest.mark.parametrize(
    ("draft", "used", "widths", "expected_pushes"),
    [
        (False, 4, [320] * 4 + [256] * 4, {1: 96}),
        (True, 4, [320] * 4 + [256] * 4, {1: 96}),
        (False, 1, [256] * 9, {1: 18}),
        (True, 1, [128] * 4 + [64] * 28, {1: 8, 2: 56}),
        (True, 0, [], {}),
    ],
)
def test_w13_result_traffic(
    draft: bool, used: int, widths: list[int], expected_pushes: dict[int, int]
) -> None:
    """H4. Aggregate logical pushes across all jobs, before any physical pipe expansion."""
    pushes: Counter[int] = Counter()
    initialized_pipes = {1, 2} if draft else {1}
    for _ in range(used):
        assert sum(widths) == 2304
        for width in widths:
            pipe = 2 if width == 64 else 1
            assert pipe in initialized_pipes
            # Gate and Up each send a main window plus a tail at N=320.
            pushes[pipe] += 4 if width == 320 else 2
    assert pushes == expected_pushes


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
