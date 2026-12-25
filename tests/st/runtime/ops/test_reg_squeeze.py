# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bit-exact squeeze and loop append acceptance, including UB guard regions."""

from functools import partial

import pypto.language as pl
import pytest
import torch
from harness import st


def _stream_entry(bits, trips=7, destination_2d=False):
    dtype = pl.UINT16 if bits == 16 else pl.UINT32
    carrier = pl.INT16 if bits == 16 else pl.INT32
    predicate_dtype = pl.FP16 if bits == 16 else pl.FP32
    lanes = 2048 // bits
    chunks = 7
    capacity = chunks * lanes + 64
    destination_shape = [2, capacity // 2] if destination_2d else [capacity]

    @pl.jit(auto_scope=False)
    def entry(
        src: pl.Tensor[[chunks, lanes], carrier],
        flags: pl.Tensor[[chunks, lanes], predicate_dtype],
        out: pl.Out[pl.Tensor[[1, capacity], carrier]],
    ):
        with pl.spmd(1):
            worker = pl.tile.get_block_idx()
            raw = pl.load(src, [worker * chunks, 0], [chunks, lanes], target_memory=pl.Mem.Vec)
            source = pl.reinterpret_view(pl.reshape(raw, [chunks * lanes]), dtype)
            predicates = pl.reshape(
                pl.load(flags, [worker * chunks, 0], [chunks, lanes], target_memory=pl.Mem.Vec),
                [chunks * lanes],
            )
            guarded = pl.tile.full([capacity], dtype=carrier, value=123)
            destination = pl.reinterpret_view(pl.reshape(guarded, destination_shape), dtype)
            status1 = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
            status2 = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                initial_ureg = pl.reg.squeeze_store_init(destination, offset=7)
                for chunk, (curr_ureg,) in pl.range(0, trips, init_values=(initial_ureg,)):
                    value = pl.reg.load(source, offset=chunk * lanes, lanes=lanes)
                    flag = pl.reg.load(predicates, offset=chunk * lanes, lanes=lanes)
                    seed = pl.reg.full_mask(lanes=lanes)
                    keep = pl.reg.compares(flag, 0.0, seed, predicate="ne")
                    next_ureg = pl.reg.squeeze_store_step(curr_ureg, destination, value, keep)
                    curr_ureg = pl.yield_(next_ureg)
                destination = pl.reg.squeeze_store_flush(curr_ureg, destination)
                status1 = pl.reg.squeeze_store_status(destination, status1)
                # A second independent stream checks state reset and original
                # destination preservation after POST_UPDATE of the first cursor.
                last = pl.reg.load(source, offset=(chunks - 1) * lanes, lanes=lanes)
                second_ureg = pl.reg.squeeze_store_init(destination, offset=capacity - 32)
                three = pl.reg.active_mask(3, lanes=lanes)
                second_ureg = pl.reg.squeeze_store_step(second_ureg, destination, last, three)
                destination = pl.reg.squeeze_store_flush(second_ureg, destination)
                status2 = pl.reg.squeeze_store_status(destination, status2)
            # Check scalar-side visibility and distinguish byte counts from the initial offsets.
            pl.tile.write(guarded, [0], pl.cast(pl.tile.read(status1, [0]), carrier))
            pl.tile.write(guarded, [1], pl.cast(pl.tile.read(status2, [0]), carrier))
            _out = pl.store(pl.reshape(guarded, [1, capacity]), [0, 0], out)
        return out

    return entry


def _paired_stream_case(bits):
    """Exercise the offset-7 example from PTOAS #1785 and a second guarded UB stream."""
    dtype = pl.UINT16 if bits == 16 else pl.UINT32
    carrier = pl.INT16 if bits == 16 else pl.INT32
    predicate_dtype = pl.FP16 if bits == 16 else pl.FP32
    lanes = 2048 // bits

    @pl.jit(auto_scope=False)
    def entry(
        src: pl.Tensor[[2, lanes], carrier],
        flags: pl.Tensor[[2, lanes], predicate_dtype],
        out: pl.Out[pl.Tensor[[2, lanes], carrier]],
    ):
        with pl.spmd(1):
            worker = pl.tile.get_block_idx()
            raw = pl.load(src, [worker * 2, 0], [2, lanes], target_memory=pl.Mem.Vec)
            source = pl.reinterpret_view(pl.reshape(raw, [2 * lanes]), dtype)
            predicates = pl.reshape(
                pl.load(flags, [worker * 2, 0], [2, lanes], target_memory=pl.Mem.Vec), [2 * lanes]
            )
            left = pl.tile.full([lanes], dtype=carrier, value=123)
            right = pl.tile.full([lanes], dtype=carrier, value=456)
            first = pl.reinterpret_view(left, dtype)
            second = pl.reinterpret_view(right, dtype)
            with pl.reg_scope():
                initial = pl.reg.squeeze_store_init(first, offset=7)
                for chunk, (current,) in pl.range(0, 2, init_values=(initial,)):
                    value = pl.reg.load(source, offset=chunk * lanes, lanes=lanes)
                    flag = pl.reg.load(predicates, offset=chunk * lanes, lanes=lanes)
                    seed = pl.reg.full_mask(lanes=lanes)
                    keep = pl.reg.compares(flag, 0.0, seed, predicate="ne")
                    updated = pl.reg.squeeze_store_step(current, first, value, keep)
                    final = pl.yield_(updated)
                _first = pl.reg.squeeze_store_flush(final, first)
                # Reset AR only after the previous flush. Even if the two loads
                # fold together, each append must still produce its own SQZN.
                state = pl.reg.squeeze_store_init(second, offset=3)
                three = pl.reg.active_mask(3, lanes=lanes)
                a = pl.reg.load(source, lanes=lanes)
                b = pl.reg.load(source, lanes=lanes)
                state = pl.reg.squeeze_store_step(state, second, a, three)
                state = pl.reg.squeeze_store_step(state, second, b, three)
                _second = pl.reg.squeeze_store_flush(state, second)
            out = pl.store(pl.reshape(left, [1, lanes]), [0, 0], out)
            out = pl.store(pl.reshape(right, [1, lanes]), [1, 0], out)
        return out

    def inputs():
        indices = torch.arange(lanes, dtype=torch.int16 if bits == 16 else torch.int32)
        src = torch.stack((indices + 10, indices + 20))
        flags = torch.zeros((2, lanes), dtype=torch.float16 if bits == 16 else torch.float32)
        flags[0, [0, 2]] = 1
        flags[1, [0, 3, 5]] = 1
        return {"src": src, "flags": flags, "out": torch.empty_like(src)}

    def golden(tensors):
        expected = torch.full_like(tensors["out"], 123)
        expected[0, 7:12] = torch.tensor([10, 12, 20, 23, 25])
        expected[1].fill_(456)
        expected[1, 3:9] = torch.tensor([10, 11, 12, 10, 11, 12])
        return {"out": expected}

    return st.case(entry, inputs=inputs, name=f"squeeze_paired_u{bits}", golden=golden, rtol=0, atol=0)


def _append_entry(bits):
    """Mix whole and prefix writes, including runtime, zero and full counts."""
    dtype = pl.UINT16 if bits == 16 else pl.UINT32
    carrier = pl.INT16 if bits == 16 else pl.INT32
    lanes = 2048 // bits
    capacity = 4 * lanes + 64

    @pl.jit(auto_scope=False)
    def entry(
        src: pl.Tensor[[4, lanes], carrier],
        counts: pl.Tensor[[1], pl.INT32],
        out: pl.Out[pl.Tensor[[1, capacity], carrier]],
    ):
        with pl.spmd(1):
            worker = pl.tile.get_block_idx()
            raw = pl.load(src, [worker * 4, 0], [4, lanes], target_memory=pl.Mem.Vec)
            source = pl.reinterpret_view(pl.reshape(raw, [4 * lanes]), dtype)
            count = pl.cast(pl.read(counts, [0]), pl.INDEX)
            guarded = pl.tile.full([capacity], dtype=carrier, value=123)
            destination = pl.reinterpret_view(guarded, dtype)
            with pl.reg_scope():
                ureg = pl.reg.squeeze_store_init(destination, offset=7)
                first = pl.reg.load(source, lanes=lanes)
                full = pl.reg.full_mask(lanes=lanes)
                ureg = pl.reg.squeeze_store_step(ureg, destination, first, full)
                second = pl.reg.load(source, offset=lanes, lanes=lanes)
                runtime_prefix = pl.reg.active_mask(count, lanes=lanes)
                ureg = pl.reg.squeeze_store_step(ureg, destination, second, runtime_prefix)
                third = pl.reg.load(source, offset=2 * lanes, lanes=lanes)
                empty = pl.reg.active_mask(0, lanes=lanes)
                ureg = pl.reg.squeeze_store_step(ureg, destination, third, empty)
                # A squeezed register has only its selected prefix defined.
                seven = pl.reg.active_mask(7, lanes=lanes)
                packed = pl.reg.squeeze(third, seven)
                three = pl.reg.active_mask(3, lanes=lanes)
                ureg = pl.reg.squeeze_store_step(ureg, destination, packed, three)
                fourth = pl.reg.load(source, offset=3 * lanes, lanes=lanes)
                ureg = pl.reg.squeeze_store_step(ureg, destination, fourth, full)
                destination = pl.reg.squeeze_store_flush(ureg, destination)
            _out = pl.store(pl.reshape(guarded, [1, capacity]), [0, 0], out)
        return out

    return entry


def _append_golden(tensors):
    src = tensors["src"]
    count = int(tensors["counts"][0])
    selected = torch.cat((src[0], src[1, :count], src[2, :3], src[3]))
    expected = torch.full_like(tensors["out"], 123)
    expected[0, 7 : 7 + selected.numel()] = selected
    return {"out": expected}


def _compute_stream_entry(bits):
    dtype = pl.UINT16 if bits == 16 else pl.UINT32
    carrier = pl.INT16 if bits == 16 else pl.INT32
    lanes = 2048 // bits
    capacity = 5 * lanes + 64

    @pl.jit(auto_scope=False)
    def entry(src: pl.Tensor[[2, lanes], carrier], out: pl.Out[pl.Tensor[[1, capacity], carrier]]):
        with pl.spmd(1):
            worker = pl.tile.get_block_idx()
            raw = pl.load(src, [worker * 2, 0], [2, lanes], target_memory=pl.Mem.Vec)
            source = pl.reinterpret_view(pl.reshape(raw, [2 * lanes]), dtype)
            guarded = pl.tile.full([capacity], dtype=carrier, value=123)
            destination = pl.reinterpret_view(guarded, dtype)
            status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
            with pl.reg_scope():
                x = pl.reg.load(source, lanes=lanes)
                lane = pl.reg.index_gen(0, lanes=lanes, dtype=dtype)
                flip = pl.reg.broadcast(lanes - 1, lanes=lanes, dtype=dtype)
                reverse = pl.reg.bitwise_xor(lane, flip)
                # Include eight inactive result lanes in each append. The
                # source of duplicate_highest lies outside the output mask.
                active = pl.reg.active_mask(lanes - 11, lanes=lanes)
                keep = pl.reg.active_mask(lanes - 3, lanes=lanes)
                state = pl.reg.squeeze_store_init(destination, offset=7)
                gathered = pl.reg.gather(source, reverse, active, base_offset=lanes)
                state = pl.reg.squeeze_store_step(state, destination, gathered, keep)
                last = pl.reg.duplicate_highest(x, active)
                state = pl.reg.squeeze_store_step(state, destination, last, keep)
                added = pl.reg.add(x, gathered, active)
                state = pl.reg.squeeze_store_step(state, destination, added, keep)
                incremented = pl.reg.adds(x, 7, active)
                state = pl.reg.squeeze_store_step(state, destination, incremented, keep)
                flipped = pl.reg.bitwise_xor(x, flip, active)
                state = pl.reg.squeeze_store_step(state, destination, flipped, keep)
                destination = pl.reg.squeeze_store_flush(state, destination)
                status = pl.reg.squeeze_store_status(destination, status)
                nbytes = pl.cast(pl.tile.read(status, [0]), dtype)
                counts = pl.reg.broadcast(nbytes, lanes=lanes, dtype=dtype)
                first = pl.reg.active_mask(1, lanes=lanes)
                _written = pl.reg.store(destination, 0, counts, first)
            _out = pl.store(pl.reshape(guarded, [1, capacity]), [0, 0], out)
        return out

    return entry


def _compute_stream_golden(tensors):
    x, row = tensors["src"]
    lanes = x.numel()
    gathered = row.flip(0)
    values = torch.stack((gathered, x[-1].expand_as(x), x + gathered, x + 7, x ^ (lanes - 1)))
    values[:, lanes - 11 :] = 0
    selected = values[:, : lanes - 3].reshape(-1)
    expected = torch.full_like(tensors["out"], 123)
    expected[0, 0] = selected.numel() * selected.element_size()
    expected[0, 7 : 7 + selected.numel()] = selected
    return {"out": expected}


def _runtime_rows_entry(bits):
    dtype = pl.UINT16 if bits == 16 else pl.UINT32
    carrier = pl.INT16 if bits == 16 else pl.INT32
    lanes = 2048 // bits
    capacity = 2 * lanes + 64

    @pl.jit(auto_scope=False)
    def entry(
        src: pl.Tensor[[3, lanes], carrier],
        row_counts: pl.Tensor[[2], pl.INT32],
        out: pl.Out[pl.Tensor[[2, capacity], carrier]],
    ):
        with pl.spmd(1):
            worker = pl.tile.get_block_idx()
            # Reserve a third row for the final lookahead load.
            raw = pl.load(src, [worker * 3, 0], [3, lanes], target_memory=pl.Mem.Vec)
            source = pl.reinterpret_view(pl.reshape(raw, [3 * lanes]), dtype)
            # Invoke the same compiled VF twice on one worker. The trip count
            # comes from device data, so both calls retain the squeeze loop.
            for sample in pl.range(0, 2):
                rows = pl.cast(pl.read(row_counts, [sample]), pl.INDEX)
                guarded = pl.tile.full([capacity], dtype=carrier, value=123)
                destination = pl.reinterpret_view(guarded, dtype)
                with pl.reg_scope():
                    first = pl.reg.load(source, lanes=lanes)
                    keep = pl.reg.active_mask(9, lanes=lanes)
                    initial = pl.reg.squeeze_store_init(destination, offset=7)
                    for row, (current, value) in pl.range(0, rows, init_values=(initial, first)):
                        updated = pl.reg.squeeze_store_step(current, destination, value, keep)
                        for _, (_cached,) in pl.range(0, rows, init_values=(value,)):
                            loaded = pl.reg.load(source, offset=(row + 1) * lanes, lanes=lanes)
                            next_value = pl.yield_(loaded)
                        final, _last_value = pl.yield_(updated, next_value)
                    _written = pl.reg.squeeze_store_flush(final, destination)
                _out = pl.store(pl.reshape(guarded, [1, capacity]), [sample, 0], out)
        return out

    return entry


def _runtime_rows_golden(tensors):
    expected = torch.full_like(tensors["out"], 123)
    for sample, rows in enumerate(tensors["row_counts"].tolist()):
        selected = tensors["src"][:rows, :9].flatten()
        expected[sample, 7 : 7 + selected.numel()] = selected
    return {"out": expected}


def _register_entry(bits):
    dtype = pl.UINT16 if bits == 16 else pl.UINT32
    carrier = pl.INT16 if bits == 16 else pl.INT32
    predicate_dtype = pl.FP16 if bits == 16 else pl.FP32
    lanes = 2048 // bits

    @pl.jit(auto_scope=False)
    def entry(
        src: pl.Tensor[[7, lanes], carrier],
        flags: pl.Tensor[[7, lanes], predicate_dtype],
        counts: pl.Tensor[[7], pl.INT32],
        out: pl.Out[pl.Tensor[[7, lanes + 64], carrier]],
    ):
        with pl.spmd(1):
            worker = pl.tile.get_block_idx()
            for row in pl.range(worker, 7):
                raw = pl.load(src, [row, 0], [1, lanes], target_memory=pl.Mem.Vec)
                source = pl.reinterpret_view(pl.reshape(raw, [lanes]), dtype)
                predicates = pl.reshape(
                    pl.load(flags, [row, 0], [1, lanes], target_memory=pl.Mem.Vec), [lanes]
                )
                count = pl.cast(pl.read(counts, [row]), pl.INDEX)
                guarded = pl.tile.full([lanes + 64], dtype=carrier, value=123)
                destination = pl.reinterpret_view(guarded, dtype)
                with pl.reg_scope():
                    value = pl.reg.load(source, lanes=lanes)
                    flag = pl.reg.load(predicates, lanes=lanes)
                    seed = pl.reg.full_mask(lanes=lanes)
                    keep = pl.reg.compares(flag, 0.0, seed, predicate="ne")
                    packed = pl.reg.squeeze(value, keep)
                    prefix = pl.reg.active_mask(count, lanes=lanes)
                    _written = pl.reg.store(destination, 32, packed, prefix)
                _out = pl.store(pl.reshape(guarded, [1, lanes + 64]), [row, 0], out)
        return out

    return entry


def _inputs(bits, pattern):
    lanes = 2048 // bits
    counts = [0, 1, lanes // 2 - 1, lanes // 2, lanes // 2 + 1, lanes - 1, lanes]
    if pattern == "empty":
        counts = [0] * 7
    elif pattern == "full":
        counts = [lanes] * 7
    # Payloads exercise unsigned high bits and UINT32 values not representable
    # in FP32. Signed host tensors carry the exact same bits to/from the device.
    values = torch.arange(7 * lanes, dtype=torch.int64).reshape(7, lanes) * 65537 + 0x80000123
    src = values.to(torch.int16 if bits == 16 else torch.int32)
    lane_order = (torch.arange(lanes) * 13) % lanes
    flags = (lane_order[None, :] < torch.tensor(counts)[:, None]).to(
        torch.float16 if bits == 16 else torch.float32
    )
    return src, flags, torch.tensor(counts, dtype=torch.int32)


def _golden(tensors, stream, trips=7):
    src, flags = tensors["src"], tensors["flags"]
    expected = torch.full_like(tensors["out"], 123)
    if stream:
        selected = src[:trips][flags[:trips] != 0]
        expected[0, 7 : 7 + selected.numel()] = selected
        expected[0, -32:-29] = src[-1, :3]
        expected[0, 0] = selected.numel() * src.element_size()
        expected[0, 1] = 3 * src.element_size()
    else:
        for row in range(7):
            selected = src[row][flags[row] != 0]
            expected[row, 32 : 32 + selected.numel()] = selected
    return {"out": expected}


def _cases():
    for bits in (16, 32):
        yield _paired_stream_case(bits)
        lanes = 2048 // bits
        carrier = torch.int16 if bits == 16 else torch.int32
        yield st.case(
            _compute_stream_entry(bits),
            inputs=lambda b=bits, ln=lanes, cr=carrier: {
                "src": _inputs(b, "mixed")[0][:2].contiguous(),
                "out": torch.empty((1, 5 * ln + 64), dtype=cr),
            },
            name=f"squeeze_store_u{bits}_compute_stream",
            golden=_compute_stream_golden,
            rtol=0,
            atol=0,
        )
        yield st.case(
            _append_entry(bits),
            inputs=lambda b=bits, ln=lanes, cr=carrier: {
                "src": _inputs(b, "mixed")[0][:4].contiguous(),
                "counts": torch.tensor([ln // 2 + 1], dtype=torch.int32),
                "out": torch.full((1, 4 * ln + 64), 123, dtype=cr),
            },
            name=f"squeeze_store_u{bits}_mixed_prefixes",
            golden=_append_golden,
            rtol=0,
            atol=0,
        )
        yield st.case(
            _runtime_rows_entry(bits),
            inputs=lambda b=bits, ln=lanes, cr=carrier: {
                "src": _inputs(b, "mixed")[0][:3].contiguous(),
                "row_counts": torch.tensor([2, 0], dtype=torch.int32),
                "out": torch.empty((2, 2 * ln + 64), dtype=cr),
            },
            name=f"squeeze_store_u{bits}_runtime_zero_trip",
            golden=_runtime_rows_golden,
            rtol=0,
            atol=0,
        )
        # A full stream crosses the row boundary of a contiguous 2D target;
        # the guard and reopen checks still refer to its flat backing storage.
        yield st.case(
            _stream_entry(bits, destination_2d=True),
            inputs=lambda b=bits, ln=lanes, cr=carrier: dict(
                zip(
                    ("src", "flags", "out"),
                    (*_inputs(b, "full")[:2], torch.full((1, 7 * ln + 64), 123, dtype=cr)),
                    strict=True,
                )
            ),
            name=f"squeeze_store_u{bits}_contiguous_2d",
            golden=partial(_golden, stream=True),
            rtol=0,
            atol=0,
        )
        for pattern in ("mixed", "empty", "full", "zero_trip"):
            yield st.case(
                _stream_entry(bits, trips=0 if pattern == "zero_trip" else 7),
                inputs=lambda b=bits, p=pattern, ln=lanes, cr=carrier: dict(
                    zip(
                        ("src", "flags", "out"),
                        (*_inputs(b, p)[:2], torch.full((1, 7 * ln + 64), 123, dtype=cr)),
                        strict=True,
                    )
                ),
                name=f"squeeze_stream_u{bits}_{pattern}",
                golden=partial(_golden, stream=True, trips=0 if pattern == "zero_trip" else 7),
                rtol=0,
                atol=0,
            )
            if pattern == "mixed":
                yield st.case(
                    _register_entry(bits),
                    inputs=lambda b=bits, p=pattern, ln=lanes, cr=carrier: dict(
                        zip(
                            ("src", "flags", "counts", "out"),
                            (*_inputs(b, p), torch.full((7, ln + 64), 123, dtype=cr)),
                            strict=True,
                        )
                    ),
                    name=f"squeeze_register_u{bits}",
                    golden=partial(_golden, stream=False),
                    rtol=0,
                    atol=0,
                )


@pytest.mark.platforms("a5")
@pytest.mark.compile(enable_buffer_ir=False)
@st.cases(*_cases())
def test_squeeze(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
