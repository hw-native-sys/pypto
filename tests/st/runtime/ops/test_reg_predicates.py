# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bit-exact A5 predication in VMI and squeeze-store scopes."""

import pypto.language as pl
import pytest
import torch
from harness import st


@pl.jit(auto_scope=False)
def _byte_keys(src: pl.Tensor[[1, 256], pl.INT8], out: pl.Out[pl.Tensor[[5, 256], pl.INT8]]):
    with pl.spmd(1):
        worker = pl.tile.get_block_idx()
        raw = pl.load(src, [worker, 0], [1, 256], target_memory=pl.Mem.Vec)
        source = pl.reshape(raw, [256])
        dst = pl.tile.create([1280], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            signed = pl.reg.load(source, lanes=256)
            digit = pl.reg.interpret_cast(signed, dtype=pl.UINT8)
            full = pl.reg.full_mask(lanes=256)
            active = pl.reg.active_mask(211, lanes=256)
            nonnegative = pl.reg.compares(signed, 0, full, predicate="ge")
            low = pl.reg.compares(signed, -64, full, predicate="lt")
            negative = pl.reg.mask_not(nonnegative, active)
            outer = pl.reg.mask_or(nonnegative, low, active)
            flip = pl.reg.broadcast(127, lanes=256, dtype=pl.UINT8)
            key = pl.reg.bitwise_xor(digit, flip, nonnegative, pmode="merge")
            zeroed = pl.reg.bitwise_xor(digit, flip, nonnegative)
            marked = pl.reg.broadcast(37, nonnegative, lanes=256, dtype=pl.UINT8)
            one = pl.reg.broadcast(1, lanes=256, dtype=pl.UINT8)
            zero = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT8)
            negative_bytes = pl.reg.select(negative, one, zero)
            outer_bytes = pl.reg.select(outer, one, zero)
            dst = pl.reg.store(dst, 0, key)
            dst = pl.reg.store(dst, 256, zeroed)
            dst = pl.reg.store(dst, 512, marked)
            dst = pl.reg.store(dst, 768, negative_bytes)
            dst = pl.reg.store(dst, 1024, outer_bytes)
        result = pl.reinterpret_view(dst, pl.INT8)
        _out = pl.store(pl.reshape(result, [5, 256]), [0, 0], out)
    return out


def _byte_keys_golden(tensors):
    x = tensors["src"][0]
    active = torch.arange(256) < 211
    nonnegative = x >= 0
    flipped = x ^ 127
    return {
        "out": torch.stack(
            (
                torch.where(nonnegative, flipped, x),
                torch.where(nonnegative, flipped, 0),
                nonnegative.to(torch.int8) * 37,
                ((~nonnegative) & active).to(torch.int8),
                ((nonnegative | (x < -64)) & active).to(torch.int8),
            )
        )
    }


@pl.jit(auto_scope=False)
def _payload_entry(src: pl.Tensor[[1, 96], pl.FP32], out: pl.Out[pl.Tensor[[1, 256], pl.INT32]]):
    with pl.spmd(1):
        row = pl.tile.get_block_idx()
        raw = pl.load(src, [row, 0], [1, 96], target_memory=pl.Mem.Vec)
        data = pl.reshape(raw, [96])
        negative_zero = pl.tile.read(data, [0])
        payload = pl.tile.read(data, [1])
        guarded = pl.tile.full([256], dtype=pl.INT32, value=123)
        with pl.reg_scope():
            flags = pl.reg.load(data, offset=32, lanes=64)
            full = pl.reg.full_mask(lanes=64)
            empty = pl.reg.active_mask(0, lanes=64)
            positive = pl.reg.compares(flags, 0.0, full, predicate="gt")
            signs = pl.reg.broadcast(negative_zero, mask=positive, lanes=64, dtype=pl.FP32)
            all_bits = pl.reg.broadcast(payload, mask=full, lanes=64, dtype=pl.FP32)
            cleared = pl.reg.broadcast(payload, mask=empty, lanes=64, dtype=pl.FP32)
            signs_i32 = pl.reg.interpret_cast(signs, dtype=pl.INT32)
            all_i32 = pl.reg.interpret_cast(all_bits, dtype=pl.INT32)
            cleared_i32 = pl.reg.interpret_cast(cleared, dtype=pl.INT32)
            guarded = pl.reg.store(guarded, value=signs_i32)
            guarded = pl.reg.store(guarded, offset=64, value=all_i32)
            guarded = pl.reg.store(guarded, offset=128, value=cleared_i32)

        destination = pl.reinterpret_view(guarded, pl.UINT32)
        status = pl.tile.create([8], dtype=pl.UINT32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            state = pl.reg.squeeze_store_init(destination, offset=192)
            flags2 = pl.reg.load(data, offset=32, lanes=64)
            full2 = pl.reg.full_mask(lanes=64)
            positive2 = pl.reg.compares(flags2, 0.0, full2, predicate="gt")
            prefix = pl.reg.active_mask(37, lanes=64)
            valid = pl.reg.active_mask(51, lanes=64)
            other = pl.reg.mask_not(positive2, control_mask=prefix)
            keep = pl.reg.mask_or(positive2, other, control_mask=valid)
            sign = pl.reg.broadcast(negative_zero, mask=positive2, lanes=64, dtype=pl.FP32)
            nan = pl.reg.broadcast(payload, mask=full2, lanes=64, dtype=pl.FP32)
            sign_bits = pl.reg.interpret_cast(sign, dtype=pl.UINT32)
            nan_bits = pl.reg.interpret_cast(nan, dtype=pl.UINT32)
            # Distinct masks expose both zeroed broadcast lanes and retained XOR lanes.
            flipped = pl.reg.bitwise_xor(nan_bits, sign_bits, prefix, pmode="merge")
            state = pl.reg.squeeze_store_step(state, destination, flipped, keep)
            destination = pl.reg.squeeze_store_flush(state, destination)
            status = pl.reg.squeeze_store_status(destination, status)
        pl.tile.write(guarded, [255], pl.cast(pl.tile.read(status, [0]), pl.INT32))
        _out = pl.store(pl.reshape(guarded, [1, 256]), [0, 0], out)
    return out


def _payload_inputs():
    src = torch.zeros((1, 96), dtype=torch.float32)
    src[0, 0] = -0.0
    src.view(torch.int32)[0, 1] = 0x7FC01234
    src[0, 32:] = torch.arange(64) % 7 - 3
    return {"src": src, "out": torch.empty((1, 256), dtype=torch.int32)}


def _payload_golden(tensors):
    # Compare integer bits to distinguish both zero signs and the exact NaN payload.
    flags = tensors["src"][0, 32:]
    lane = torch.arange(flags.numel())
    positive = flags > 0
    sign, payload = tensors["src"].view(torch.int32)[0, :2]
    expected = torch.full_like(tensors["out"], 123)
    expected[0, :64] = torch.where(positive, sign, 0)
    expected[0, 64:128] = payload
    expected[0, 128:192] = 0
    keep = (lane < 37) | ((lane < 51) & positive)
    selected = torch.where((lane < 37) & positive, payload ^ sign, payload)[keep]
    expected[0, 192 : 192 + selected.numel()] = selected
    expected[0, 255] = selected.numel() * selected.element_size()
    return {"out": expected}


@pytest.mark.platforms("a5")
@pytest.mark.compile(enable_buffer_ir=False)
@st.cases(
    st.case(
        _byte_keys,
        # Visit every byte once, interleaving both signs across the tail boundary.
        inputs=lambda: {
            "src": (torch.arange(256) * 73 + 19).to(torch.int8).reshape(1, 256),
            "out": torch.full((5, 256), -23, dtype=torch.int8),
        },
        name="byte_key_predication",
        golden=_byte_keys_golden,
        rtol=0,
        atol=0,
    ),
    st.case(
        _payload_entry,
        inputs=_payload_inputs,
        name="reg_predicate_payloads",
        golden=_payload_golden,
        rtol=0,
        atol=0,
    ),
)
def test_reg_predicates(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
