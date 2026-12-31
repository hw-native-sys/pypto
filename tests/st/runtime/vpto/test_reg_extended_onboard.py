# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 numerical acceptance for extended registers, scalar bases and unmasked rearrangements."""

import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pypto.language as pl
import pytest
import torch

_ST_DIR = Path(__file__).resolve().parents[2]
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

from harness import st  # noqa: E402

pytestmark = pytest.mark.platforms("a5", reason="Extended VMI operations require A5 hardware")
ROOT = Path(__file__).resolve().parents[4]
LENGTHS = (0, 1, 31, 32, 37, 63, 64)
CASES = (
    "float32",
    "integer_u32",
    "integer_i32",
    "mask_prefix_sum",
    "indexed_f32",
    "indexed_u32",
    "indexed_f16",
    "indexed_base_f32",
    "indexed_base_f16",
    "histogram128",
    "histogram256",
    "histogram256_g16",
    "reinterpret",
    "mx_quant",
    "unmasked_f32",
    "unmasked_bf16",
    "block_stride128",
    "block_stride256",
)
FLOAT_OPS = ("expdif", "axpy", "mula", "lrelu", "prelu")
INTEGER_OPS = ("mull", "addc", "subc", "addcs", "subcs", "intlv", "dintlv")
MX_OPS = ("reduce_max", "reduce_sum", "group_broadcast")
# PyPTO operation name -> PTOAS mnemonic, for the ops whose mnemonic is not the
# name with a `v` prefix. The reductions share one opcode with their grouped
# form, and the grouped broadcast carries no prefix at all.
MNEMONICS = {
    "reduce_max": "vcmax",
    "reduce_sum": "vcadd",
    "create_group_mask": "create_group_mask",
    "group_broadcast": "group_broadcast",
    "mask_prefix_sum": "active_prefix_index",
}

_CASE_SRC_DTYPES: dict[str, Any] = {
    "integer_u32": pl.UINT32,
    "integer_i32": pl.INT32,
    "mask_prefix_sum": pl.INT32,
    "indexed_u32": pl.UINT32,
    "indexed_f16": pl.FP16,
    "indexed_base_f32": pl.FP32,
    "indexed_base_f16": pl.FP16,
    "histogram128": pl.UINT8,
    "histogram256": pl.UINT8,
    "histogram256_g16": pl.UINT8,
    "reinterpret": pl.UINT32,
    "unmasked_bf16": pl.UINT16,
    "block_stride128": pl.UINT16,
    "block_stride256": pl.UINT16,
}


def _mask_prefix_sum_body():
    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], pl.INT32],
        out: pl.InOut[pl.Tensor[[1, 1024], pl.INT32]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1024], pl.INT32]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec), [256])
        c = pl.reshape(pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec), [1024])
        with pl.reg_scope():
            x = pl.reg.load(a, lanes=64)
            seed = pl.reg.full_mask(lanes=64)
            mask = pl.reg.compares(x, n, seed, predicate="lt")
            counts = pl.reg.mask_prefix_sum(mask)
            c = pl.reg.store(c, value=counts)
        pl.store(pl.reshape(c, [1, 1024]), [0, 0], out)
        return out

    return body


def _histogram_body(bins: int, groups: int):
    group_size = 256 // groups
    const_active = 7 if groups == 16 else 37
    dtype, output_dtype = pl.UINT8, pl.UINT16

    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], dtype],
        out: pl.InOut[pl.Tensor[[1, 1024], output_dtype]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1024], output_dtype]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec), [256])
        c = pl.reshape(pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec), [1024])
        limit_count = pl.cast(n * groups, pl.INT32)
        active = pl.cast(n, pl.INDEX)
        with pl.reg_scope():
            x = pl.reg.load(a, lanes=256)
            acc = pl.reg.load(c, lanes=bins)
            grouped = pl.reg.create_group_mask(const_active, num_groups=groups, group_size=group_size)
            idx = pl.reg.index_gen(0, lanes=256, dtype=pl.INT32)
            limit = pl.reg.broadcast(limit_count, lanes=256, dtype=pl.INT32)
            seed = pl.reg.full_mask(lanes=256)
            prefix = pl.reg.compare(idx, limit, seed, predicate="lt")
            mask = pl.reg.mask_and(grouped, prefix)
            # First update consumes the runtime per-group count directly; the
            # second retains coverage of the constant mask intersected with a prefix.
            dynamic_mask = pl.reg.create_group_mask(active, num_groups=groups, group_size=group_size)
            h = pl.reg.chist(acc, x, dynamic_mask)
            d = pl.reg.dhist(acc, x, dynamic_mask)
            h2 = pl.reg.chist(h, x, mask)
            c = pl.reg.store(c, offset=256, value=h)
            c = pl.reg.store(c, offset=512, value=d)
            c = pl.reg.store(c, offset=768, value=h2)
            # chist writes over its original accumulator. dhist reloads its
            # output and updates that same interval, exercising both SSA-ordered
            # writeback and PTOAS store-to-load synchronization on real hardware.
            c = pl.reg.store(c, offset=0, value=h)
            d_acc = pl.reg.load(c, offset=512, lanes=bins)
            d2 = pl.reg.dhist(d_acc, x, mask)
            c = pl.reg.store(c, offset=512, value=d2)
        c = pl.reshape(c, [1, 1024])
        pl.store(c, [0, 0], out)
        return out

    return body


def _reinterpret_body():
    dtype = pl.UINT32

    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], dtype],
        out: pl.InOut[pl.Tensor[[1, 1024], dtype]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1024], dtype]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec), [256])
        c = pl.reshape(pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec), [1024])
        active = pl.cast(n // 4, pl.INDEX)
        narrow_active = pl.cast(n, pl.INDEX)
        with pl.reg_scope():
            x = pl.reg.load(a, lanes=64)
            bytes_ = pl.reg.interpret_cast(x, dtype=pl.UINT8)
            mask = pl.reg.create_group_mask(narrow_active, num_groups=4, group_size=64)
            zero = pl.reg.broadcast(0, lanes=256, dtype=pl.UINT8)
            selected = pl.reg.select(mask, bytes_, zero)
            words = pl.reg.interpret_cast(selected, dtype=pl.UINT32)
            floats = pl.reg.interpret_cast(x, dtype=pl.FP32)
            restored = pl.reg.interpret_cast(floats, dtype=pl.UINT32)
            halves = pl.reg.interpret_cast(x, dtype=pl.FP16)
            half_bits = pl.reg.interpret_cast(halves, dtype=pl.UINT16)
            half_mask = pl.reg.create_group_mask(narrow_active, num_groups=2, group_size=64)
            half_zero = pl.reg.broadcast(0, lanes=128, dtype=pl.UINT16)
            selected_halves = pl.reg.select(half_mask, half_bits, half_zero)
            selected_half_words = pl.reg.interpret_cast(selected_halves, dtype=pl.UINT32)
            bfloat = pl.reg.interpret_cast(half_bits, dtype=pl.BF16)
            restored_half = pl.reg.interpret_cast(bfloat, dtype=pl.UINT32)
            dynamic_mask = pl.reg.create_group_mask(active, num_groups=4, group_size=16)
            zeros = pl.reg.broadcast(0, lanes=64, dtype=pl.UINT32)
            dynamic_selected = pl.reg.select(dynamic_mask, x, zeros)
            signed = pl.reg.interpret_cast(x, dtype=pl.INT32)
            restored_signed = pl.reg.interpret_cast(signed, dtype=pl.UINT32)
            c = pl.reg.store(c, offset=64, value=words)
            c = pl.reg.store(c, offset=128, value=restored)
            c = pl.reg.store(c, offset=192, value=restored_half)
            c = pl.reg.store(c, offset=256, value=restored_signed)
            c = pl.reg.store(c, offset=320, value=dynamic_selected)
            c = pl.reg.store(c, offset=384, value=selected_half_words)
        c = pl.reshape(c, [1, 1024])
        pl.store(c, [0, 0], out)
        return out

    return body


def _indexed_body(dtype):
    index_dtype = pl.UINT16 if dtype == pl.FP16 else pl.UINT32

    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], dtype],
        out: pl.InOut[pl.Tensor[[1, 1024], dtype]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1024], dtype]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec), [256])
        c = pl.reshape(pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec), [1024])
        with pl.reg_scope():
            idx = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
            seed = pl.reg.full_mask(lanes=64)
            mask = pl.reg.compare(idx, limit, seed, predicate="lt")
            offsets = pl.reg.index_gen(0, lanes=64, dtype=index_dtype)
            three = pl.reg.broadcast(3, lanes=64, dtype=index_dtype)
            last = pl.reg.broadcast(255, lanes=64, dtype=index_dtype)
            scaled = pl.reg.mul(offsets, three)
            reverse = pl.reg.sub(last, scaled)
            values = pl.reg.gather(a, reverse, mask)
            x = pl.reg.load(a, lanes=64)
            y = pl.reg.load(a, offset=64, lanes=64)
            z = pl.reg.load(a, offset=128, lanes=64)
            # Preserve reads from both sides of a write (WAR/RAW), then
            # overwrite twice with independent payloads (WAW). PTOAS must
            # provide ordering without frontend VV_ALL fences.
            before = pl.reg.gather(c, reverse, mask)
            c = pl.reg.scatter(c, reverse, x, mask)
            reread = pl.reg.gather(c, reverse, mask)
            c = pl.reg.scatter(c, reverse, y, mask)
            c = pl.reg.scatter(c, reverse, z, mask)
            final = pl.reg.gather(c, reverse, mask)
            repeated = pl.reg.broadcast(7, lanes=64, dtype=index_dtype)
            repeats = pl.reg.gather(a, repeated, mask)
            c = pl.reg.store(c, offset=320, value=values)
            c = pl.reg.store(c, offset=448, value=reread)
            c = pl.reg.store(c, offset=576, value=repeats)
            c = pl.reg.store(c, offset=704, value=before)
            c = pl.reg.store(c, offset=832, value=final)
        c = pl.reshape(c, [1, 1024])
        pl.store(c, [0, 0], out)
        return out

    return body


def _indexed_base_body(dtype):
    """Compose scalar element bases with nonzero Tile view origins."""
    index_dtype = pl.UINT16 if dtype == pl.FP16 else pl.UINT32

    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], dtype],
        out: pl.InOut[pl.Tensor[[1, 1024], dtype]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1024], dtype]:
        loaded = pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec)
        a = pl.reshape(pl.slice(loaded, [1, 224], [0, 32]), [224])
        c = pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec)
        destination = pl.reshape(pl.slice(c, [1, 256], [0, 32]), [256])
        c = pl.reshape(c, [1024])
        base = pl.cast(32 + n, pl.INDEX)
        active = pl.cast(n, pl.INDEX)
        with pl.reg_scope():
            lane = pl.reg.index_gen(0, lanes=64, dtype=index_dtype)
            full = pl.reg.full_mask(lanes=64)
            scaled = pl.reg.shift_lefts(lane, 1, full)
            last = pl.reg.broadcast(127, lanes=64, dtype=index_dtype)
            offsets = pl.reg.sub(last, scaled, full)
            mask = pl.reg.active_mask(active, lanes=64)
            fixed = pl.reg.gather(a, offsets, mask, base_offset=16)
            dynamic = pl.reg.gather(a, offsets, mask, base_offset=base)
            updated = pl.reg.scatter(destination, offsets, fixed, mask, base_offset=16)
            fixed_read = pl.reg.gather(updated, offsets, mask, base_offset=16)
            updated = pl.reg.scatter(updated, offsets, dynamic, mask, base_offset=base)
            dynamic_read = pl.reg.gather(updated, offsets, mask, base_offset=base)
            c = pl.reg.store(c, offset=384, value=fixed)
            c = pl.reg.store(c, offset=512, value=dynamic)
            c = pl.reg.store(c, offset=640, value=fixed_read)
            c = pl.reg.store(c, offset=768, value=dynamic_read)
        c = pl.reshape(c, [1, 1024])
        pl.store(c, [0, 0], out)
        return out

    return body


def _mx_quant_body():
    """MX group scaling entirely in registers: grouped amax, broadcast, divide."""

    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], pl.FP32],
        out: pl.InOut[pl.Tensor[[1, 1024], pl.FP32]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1024], pl.FP32]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec), [256])
        c = pl.reshape(pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec), [1024])
        with pl.reg_scope():
            value = pl.reg.load(a, lanes=64)
            full = pl.reg.full_mask(lanes=64)
            idx = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
            active = pl.reg.compare(idx, limit, full, predicate="lt")
            magnitude = pl.reg.abs(value, full)
            amax = pl.reg.reduce_max(magnitude, full, group_size=32)
            total = pl.reg.reduce_sum(value, full, reassoc=True, group_size=32)
            scale = pl.reg.group_broadcast(amax, lanes=64)
            sums = pl.reg.group_broadcast(total, lanes=64)
            scaled = pl.reg.div(value, scale, active)
            c = pl.reg.store(c, offset=64, value=value)
            c = pl.reg.store(c, offset=128, value=scale)
            c = pl.reg.store(c, offset=192, value=scaled)
            c = pl.reg.store(c, offset=256, value=sums)
            c = pl.reg.store(c, offset=320, value=amax)
        c = pl.reshape(c, [1, 1024])
        pl.store(c, [0, 0], out)
        return out

    return body


def _unmasked_body(dtype):
    register_dtype = pl.BF16 if dtype == pl.UINT16 else pl.FP32

    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], dtype],
        out: pl.InOut[pl.Tensor[[1, 1024], dtype]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1024], dtype]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec), [256])
        c = pl.reshape(pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec), [1024])
        with pl.reg_scope():
            first = pl.reg.load(a, lanes=128)
            second = pl.reg.load(a, offset=128, lanes=128)
            x = pl.reg.interpret_cast(first, dtype=register_dtype)
            y = pl.reg.interpret_cast(second, dtype=register_dtype)
            low, high = pl.reg.intlv(x, y)
            even, odd = pl.reg.dintlv(x, y)
            low_bits = pl.reg.interpret_cast(low, dtype=dtype)
            high_bits = pl.reg.interpret_cast(high, dtype=dtype)
            even_bits = pl.reg.interpret_cast(even, dtype=dtype)
            odd_bits = pl.reg.interpret_cast(odd, dtype=dtype)
            c = pl.reg.store(c, offset=64, value=low_bits)
            c = pl.reg.store(c, offset=192, value=high_bits)
            c = pl.reg.store(c, offset=448, value=even_bits)
            c = pl.reg.store(c, offset=576, value=odd_bits)
        c = pl.reshape(c, [1, 1024])
        pl.store(c, [0, 0], out)
        return out

    return body


def _float32_body():
    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], pl.FP32],
        out: pl.InOut[pl.Tensor[[1, 1024], pl.FP32]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1024], pl.FP32]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec), [256])
        c = pl.reshape(pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec), [1024])
        with pl.reg_scope():
            x = pl.reg.load(a, offset=0, lanes=64)
            y = pl.reg.load(a, offset=64, lanes=64)
            z = pl.reg.load(a, offset=128, lanes=64)
            idx = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
            seed = pl.reg.full_mask(lanes=64)
            mask = pl.reg.compare(idx, limit, seed, predicate="lt")
            e = pl.reg.expdif(x, y, mask)
            ax = pl.reg.axpy(x, y, 0.75, mask)
            ma = pl.reg.mula(z, x, y, mask)
            lr = pl.reg.lrelu(x, 0.125, mask)
            pr = pl.reg.prelu(x, y, mask)
            c = pl.reg.store(c, offset=64, value=e)
            c = pl.reg.store(c, offset=128, value=ax)
            c = pl.reg.store(c, offset=192, value=ma)
            c = pl.reg.store(c, offset=256, value=lr)
            c = pl.reg.store(c, offset=320, value=pr)
        c = pl.reshape(c, [1, 1024])
        pl.store(c, [0, 0], out)
        return out

    return body


def _integer_body(dtype):
    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], dtype],
        out: pl.InOut[pl.Tensor[[1, 1024], dtype]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 1024], dtype]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec), [256])
        c = pl.reshape(pl.load(out, [0, 0], [1, 1024], target_memory=pl.MemorySpace.Vec), [1024])
        with pl.reg_scope():
            x = pl.reg.load(a, offset=0, lanes=64)
            y = pl.reg.load(a, offset=64, lanes=64)
            ci = pl.reg.load(a, offset=128, lanes=64)
            idx = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
            seed = pl.reg.full_mask(lanes=64)
            mask = pl.reg.compare(idx, limit, seed, predicate="lt")
            zero = pl.reg.broadcast(0, lanes=64, dtype=dtype)
            one = pl.reg.broadcast(1, lanes=64, dtype=dtype)
            carry_in = pl.reg.compare(ci, zero, seed, predicate="ne")
            lo, hi = pl.reg.mull(x, y, mask)
            add, ac = pl.reg.addc(x, y, mask)
            sub, sc = pl.reg.subc(x, y, mask)
            adds, asc = pl.reg.addcs(x, y, carry_in, mask)
            subs, ssc = pl.reg.subcs(x, y, carry_in, mask)
            il, ih = pl.reg.intlv(x, y, mask)
            de, do = pl.reg.dintlv(x, y, mask)
            acv = pl.reg.select(ac, one, zero)
            scv = pl.reg.select(sc, one, zero)
            ascv = pl.reg.select(asc, one, zero)
            sscv = pl.reg.select(ssc, one, zero)
            c = pl.reg.store(c, offset=64, value=lo)
            c = pl.reg.store(c, offset=128, value=hi)
            c = pl.reg.store(c, offset=192, value=add)
            c = pl.reg.store(c, offset=256, value=acv)
            c = pl.reg.store(c, offset=320, value=sub)
            c = pl.reg.store(c, offset=384, value=scv)
            c = pl.reg.store(c, offset=448, value=adds)
            c = pl.reg.store(c, offset=512, value=ascv)
            c = pl.reg.store(c, offset=576, value=subs)
            c = pl.reg.store(c, offset=640, value=sscv)
            c = pl.reg.store(c, offset=704, value=il)
            c = pl.reg.store(c, offset=768, value=ih)
            c = pl.reg.store(c, offset=832, value=de)
            c = pl.reg.store(c, offset=896, value=do)
        c = pl.reshape(c, [1, 1024])
        pl.store(c, [0, 0], out)
        return out

    return body


def _block_stride_body(lanes: int):
    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 256], pl.UINT16],
        out: pl.InOut[pl.Tensor[[1, 4096], pl.BF16]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 4096], pl.BF16]:
        a = pl.reshape(pl.load(src, [0, 0], [1, 256], target_memory=pl.MemorySpace.Vec), [256])
        c = pl.reshape(pl.load(out, [0, 0], [1, 4096], target_memory=pl.MemorySpace.Vec), [4096])
        active = pl.cast(n, pl.INDEX)
        with pl.reg_scope():
            raw = pl.reg.load(a, lanes=lanes)
            decoded = pl.reg.interpret_cast(raw, dtype=pl.BF16)
            scale = pl.reg.broadcast(2.0, lanes=lanes, dtype=pl.BF16)
            values = pl.reg.mul(decoded, scale)
            mask = pl.reg.active_mask(active, lanes=lanes)
            c = pl.reg.store(c, 16, values, mask, block_stride=16)
        c = pl.reshape(c, [1, 4096])
        pl.store(c, [0, 0], out)
        return out

    return body


def _block_stride_program(lanes: int):
    body = _block_stride_body(lanes)

    @pl.jit
    def dispatch(
        src: pl.Tensor[[1, 256], pl.UINT16],
        out: pl.InOut[pl.Tensor[[1, 4096], pl.BF16]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 4096], pl.BF16]:
        return body(src, out, n)

    return dispatch


def _case_types_and_body(case: str) -> tuple[Any, Any, int, Any]:
    if case.startswith("block_stride"):
        lanes = int(case.removeprefix("block_stride"))
        return pl.UINT16, pl.BF16, 4096, _block_stride_body(lanes)
    dtype = _CASE_SRC_DTYPES.get(case, pl.FP32)
    output_dtype = pl.UINT16 if case.startswith("histogram") else dtype
    bins = 128 if case == "histogram128" else 256
    if case == "mask_prefix_sum":
        body = _mask_prefix_sum_body()
    elif case == "float32":
        body = _float32_body()
    elif case.startswith("histogram"):
        body = _histogram_body(bins, groups=16 if case == "histogram256_g16" else 4)
    elif case == "reinterpret":
        body = _reinterpret_body()
    elif case == "mx_quant":
        body = _mx_quant_body()
    elif case.startswith("unmasked_"):
        body = _unmasked_body(dtype)
    elif case.startswith("indexed_base_"):
        body = _indexed_base_body(dtype)
    elif case.startswith("integer_"):
        body = _integer_body(dtype)
    else:
        body = _indexed_body(dtype)
    return dtype, output_dtype, 1024, body


def _program(case: str):
    if case.startswith("block_stride"):
        return _block_stride_program(int(case.removeprefix("block_stride")))
    dtype, output_dtype, out_cols, body = _case_types_and_body(case)

    @pl.jit
    def dispatch(
        src: pl.Tensor[[1, 256], dtype],
        out: pl.InOut[pl.Tensor[[1, out_cols], output_dtype]],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, out_cols], output_dtype]:
        return body(src, out, n)

    return dispatch


def _expected_ops(case: str) -> tuple[str, ...]:
    if case == "float32":
        return FLOAT_OPS
    if case.startswith("integer_"):
        return INTEGER_OPS
    if case.startswith("histogram"):
        return ("chist", "dhist", "create_group_mask")
    if case == "reinterpret":
        return ("interpret_cast", "create_group_mask")
    if case == "mx_quant":
        return MX_OPS
    if case.startswith("block_stride"):
        return ("mul", "store")
    if case.startswith("unmasked_"):
        return ("intlv", "dintlv")
    if case == "mask_prefix_sum":
        return ("mask_prefix_sum",)
    return ("gather", "scatter")


def _check_emitted_vpto(case: str, work_dir: Path) -> None:
    helpers = [p.read_text() for p in sorted((work_dir / "vpto").rglob("*.pto"))]
    assert helpers, case
    assert "vpto_sources" in (work_dir / "kernel_config.py").read_text(), case
    for op in _expected_ops(case):
        mnemonic = MNEMONICS.get(op, f"v{op}")
        assert any(f"pto.vmi.{mnemonic}" in helper for helper in helpers), (case, op)
    if case == "mx_quant":
        # The grouped forms must carry the group COUNT, not the group width,
        # and the reduction result must be narrowed to one lane per group.
        assert any("{group = 2" in helper for helper in helpers), case
        assert any("vreg<2xf32>" in helper for helper in helpers), case
    if case.startswith("indexed_"):
        assert all('pto.mem_bar "VV_ALL"' not in helper for helper in helpers), case


def _inputs(case: str, repeat: int) -> np.ndarray:
    if case == "mask_prefix_sum":
        # n=0 and n=64 exercise the empty and full masks. For repeat 0,
        # n=1 sets only the last bit. Other lengths produce sparse masks.
        return np.resize(np.roll((np.arange(64, dtype=np.int32) * 17 + 17) % 64, repeat), 256)
    if case == "unmasked_bf16" or case.startswith("block_stride"):
        # Distinct finite BF16 bit patterns test lane ordering without rounding
        # or NaN equality obscuring a misplaced payload. UINT16 transports the
        # bits through NumPy; the kernel reinterprets them as BF16 registers.
        bits = (0x3E00 + np.arange(256, dtype=np.uint16) * 13).astype(np.uint16)
        bits[::3] |= np.uint16(0x8000)
        return np.roll(bits, repeat * 37)
    if case == "unmasked_f32":
        return (np.arange(256, dtype=np.float32) * 0.25 - 31.75 + repeat * 0.125).astype(np.float32)
    if case.startswith("indexed_base_"):
        dtype = np.float16 if case.endswith("f16") else np.float32
        return (np.arange(256) * 3 - 256 + repeat * 1024).astype(dtype)
    if case == "mx_quant":
        pattern = np.array([8.0, -4.0, 2.0, -1.0, 0.0, 6.0, -5.0, 3.0], dtype=np.float32)
        values = np.zeros(256, dtype=np.float32)
        values[:32] = np.resize(np.roll(pattern, repeat), 32)
        values[32:64] = np.resize(np.roll(pattern / 8.0, repeat), 32)
        return values
    if case.startswith("histogram"):
        if repeat == 0:
            return (np.arange(256, dtype=np.uint16) * 127).astype(np.uint8)
        return np.resize(np.array([0, 1, 126, 127, 128, 129, 254, 255], dtype=np.uint8), 256)
    if case == "reinterpret":
        patterns = np.array(
            [0, 0x80000000, 0x3F800000, 0x7FC12345, 0x7F800000, 0xFF800000, 0x12345678, 0xFFFFFFFF],
            dtype=np.uint32,
        )
        return np.resize(np.roll(patterns, repeat), 256)
    if case.startswith("integer_"):
        patterns = np.array(
            [0, 1, 0xFFFFFFFF, 0x80000000, 0x7FFFFFFF, 123456789, 0xFFFFFFFE, 987654321],
            dtype=np.uint32,
        )
        data = np.resize(np.roll(patterns, repeat), 256)
        data[64:128] = np.resize(np.roll(patterns, 3 + repeat), 64)
        data[128:192] = (np.arange(64) + repeat) % 2
        return data.view(np.int32) if case == "integer_i32" else data
    if case == "indexed_u32":
        return np.arange(256, dtype=np.uint32) * 104729 + repeat * 31
    dtype = np.float16 if case == "indexed_f16" else np.float32
    values = ((np.arange(256) % 29) * 0.125 - 1.75 + repeat * 0.25).astype(dtype)
    if case == "float32":
        values[64:128] = (np.arange(64) % 11) * 0.125 + 0.5
    return values


def _initial(case: str, data: np.ndarray) -> np.ndarray:
    if case.startswith("block_stride"):
        return np.full(4096, 0xA55A, dtype=np.uint16)
    if case == "unmasked_bf16":
        return np.full(1024, 0xA55A, dtype=np.uint16)
    if case.startswith("histogram"):
        initial = np.full(1024, 0xCCCC, dtype=np.uint16)
        bins = 128 if case == "histogram128" else 256
        initial[:bins] = ((65530 + np.arange(bins) % 11) % 65536).astype(np.uint16)
        return initial
    return np.full(1024, 0xDEADBEEF if data.dtype == np.uint32 else -777, dtype=data.dtype)


def _golden(case: str, data: np.ndarray, n: int) -> np.ndarray:
    expected = _initial(case, data)
    if case == "mask_prefix_sum":
        expected[0] = 0
        expected[1:64] = np.cumsum(data[:63] < n)
        return expected
    if case.startswith("block_stride"):
        nd = expected.reshape(16, 256).copy()
        nd[1, :n] = data[:n] + np.uint16(0x80)
        return nd.reshape(16, 16, 16).transpose(1, 0, 2).copy().reshape(-1)
    if case.startswith("unmasked_"):
        x, y = data[:128], data[128:]
        interleaved = np.column_stack((x, y)).reshape(-1)
        expected[64:192] = interleaved[:128]
        expected[192:320] = interleaved[128:]
        expected[448:576] = data[::2]
        expected[576:704] = data[1::2]
        return expected
    if case.startswith("indexed_base_"):
        offsets = 127 - np.arange(64) * 2
        fixed = 32 + 16 + offsets
        dynamic = 32 + 32 + n + offsets
        expected[fixed[:n]] = data[fixed[:n]]
        expected[dynamic[:n]] = data[dynamic[:n]]
        for start, indices in ((384, fixed), (512, dynamic), (640, fixed), (768, dynamic)):
            expected[start : start + 64] = 0
            expected[start : start + n] = data[indices[:n]]
        return expected
    if case == "mx_quant":
        lane = np.arange(64)
        first_group = lane < 32
        scale = np.where(first_group, 8.0, 1.0).astype(np.float32)
        sums = np.where(first_group, 36.0, 4.5).astype(np.float32)
        expected[64:128] = data[:64]
        expected[128:192] = scale
        expected[192:256] = np.where(lane < n, data[:64] / scale, 0.0)
        expected[256:320] = sums
        expected[320:322] = (8.0, 1.0)
        return expected
    if case.startswith("histogram"):
        bins = 128 if case == "histogram128" else 256
        lanes = np.arange(256)
        groups, group_size, const_active = (16, 16, 7) if case == "histogram256_g16" else (4, 64, 37)
        counts = np.bincount(data[lanes % group_size < n], minlength=256)
        second_mask = (lanes % group_size < const_active) & (lanes < n * groups)
        second_counts = np.bincount(data[second_mask], minlength=256)
        cumulative = np.cumsum(counts)[:bins]
        acc = expected[:bins].astype(np.uint64)
        expected[256 : 256 + bins] = ((acc + cumulative) % 65536).astype(np.uint16)
        expected[:bins] = ((acc + cumulative) % 65536).astype(np.uint16)
        expected[512 : 512 + bins] = (acc + counts[:bins] + second_counts[:bins]).astype(np.uint16)
        expected[768 : 768 + bins] = (acc + cumulative + np.cumsum(second_counts)[:bins]).astype(np.uint16)
        return expected
    if case == "reinterpret":
        bits = data[:64].view(np.uint8).copy()
        bits[np.arange(256) % 64 >= n] = 0
        expected[64:128] = bits.view(np.uint32)
        halves = data[:64].view(np.uint16).copy()
        halves[np.arange(128) % 64 >= n] = 0
        expected[384:448] = halves.view(np.uint32)
        expected[320:384] = np.where(np.arange(64) % 16 < n // 4, data[:64], 0)
        for offset in (128, 192, 256):
            expected[offset : offset + 64] = data[:64]
        return expected
    return _golden_arithmetic_or_indexed(case, data, expected, n)


def _golden_arithmetic_or_indexed(case: str, data: np.ndarray, expected: np.ndarray, n: int) -> np.ndarray:
    x, y, z = (data[start : start + 64] for start in (0, 64, 128))
    if case == "float32":
        xd, yd, zd = x.astype(np.float64), y.astype(np.float64), z.astype(np.float64)
        results = [
            np.exp(xd - yd),
            xd * 0.75 + yd,
            zd + xd * yd,
            np.where(xd > 0, xd, xd * 0.125),
            np.maximum(xd, 0) + yd * np.minimum(xd, 0),
        ]
    elif case.startswith("integer_"):
        ux, uy = x.view(np.uint32).astype(object), y.view(np.uint32).astype(object)
        ci = z.astype(object)
        product = x.astype(object) * y.astype(object)
        summed, difference = ux + uy, ux - uy
        summed_c, difference_c = ux + uy + ci, ux - uy - (1 - ci)
        interleaved = np.column_stack((x, y)).reshape(-1)
        combined = np.concatenate((x, y))
        raw = [
            product,
            product >> 32,
            summed,
            summed > 0xFFFFFFFF,
            difference,
            ux >= uy,
            summed_c,
            summed_c > 0xFFFFFFFF,
            difference_c,
            ux >= uy + (1 - ci),
            interleaved[:64],
            interleaved[64:],
            combined[::2],
            combined[1::2],
        ]
        results = [
            np.array([int(v) & 0xFFFFFFFF for v in result], dtype=np.uint32).view(data.dtype)
            for result in raw
        ]
    else:
        indices = 255 - np.arange(64) * 3
        before = expected[indices].copy()
        expected[indices[:n]] = z[:n]
        for start, values in (
            (320, data[indices]),
            (448, x),
            (576, np.full(64, data[7], dtype=data.dtype)),
            (704, before),
            (832, z),
        ):
            expected[start : start + 64] = 0
            expected[start : start + n] = values[:n]
        return expected
    for index, result in enumerate(results, 1):
        start = index * 64
        expected[start : start + 64] = 0
        expected[start : start + n] = result[:n]
    return expected


def _case_lengths(case: str) -> tuple[int, ...]:
    if case == "histogram256_g16":
        return (0, 1, 7, 8, 15, 16)
    if case.startswith("block_stride"):
        lanes = int(case.removeprefix("block_stride"))
        return tuple(n for n in (0, 1, 15, 16, 17, 37, 127, 128, 129, 255, 256) if n <= lanes)
    return LENGTHS


@pytest.mark.stages("compile")
@st.cases(*[st.case(_program(c), name=f"reg_extended_{c}") for c in CASES])
def test_reg_extended_onboard(case_run: st.CaseRun, case_handle) -> None:
    case = case_run.case.name.removeprefix("reg_extended_")
    _check_emitted_vpto(case, case_run.work_dir)
    if case_handle is None:
        return
    strided = case.startswith("block_stride")
    for repeat in range(2):
        data = _inputs(case, repeat)
        src = torch.from_numpy(data.reshape(1, 256).copy())
        for n in _case_lengths(case):
            expected = _golden(case, data, n)
            actual = torch.from_numpy(_initial(case, data).reshape(1, -1))
            if strided:
                actual = actual.view(torch.bfloat16)
            case_handle(src, actual, n)
            observed = actual.view(torch.uint16).numpy()[0] if strided else actual.numpy()[0]
            label = f"{case}, repeat={repeat}, n={n}"
            if case == "float32":
                np.testing.assert_allclose(observed, expected, rtol=3e-5, atol=2e-6, err_msg=label)
            else:
                np.testing.assert_array_equal(observed, expected, err_msg=label)


@pl.jit.incore
def _load_fp8_scales(
    src: pl.Tensor[[16, 288], pl.INT8], out: pl.Out[pl.Tensor[[2, 256], pl.UINT8]]
) -> pl.Tensor[[2, 256], pl.UINT8]:
    raw = pl.load(src, [0, 0], [16, 288], target_memory=pl.Mem.Vec)
    records = pl.reinterpret_view(raw, pl.FP8E4M3FN)
    dst = pl.tile.create([512], pl.UINT8, target_memory=pl.Mem.Vec)
    with pl.reg_scope():
        first = pl.reg.load(records, 256, lanes=256, block_stride=9)
        second = pl.reg.load(records, 2560, lanes=256, block_stride=9)
        lo = pl.reg.interpret_cast(first, dtype=pl.UINT8)
        hi = pl.reg.interpret_cast(second, dtype=pl.UINT8)
        dst = pl.reg.store(dst, value=lo)
        dst = pl.reg.store(dst, 256, hi)
    pl.store(pl.reshape(dst, [2, 256]), [0, 0], out)
    return out


@pl.jit
def _fp8_scales(
    src: pl.Tensor[[16, 288], pl.INT8], out: pl.Out[pl.Tensor[[2, 256], pl.UINT8]]
) -> pl.Tensor[[2, 256], pl.UINT8]:
    return _load_fp8_scales(src, out)


@pytest.mark.stages("compile")
@st.cases(st.case(_fp8_scales, name="reg_fp8_scale_load"))
def test_fp8_scale_load_onboard(case_run: st.CaseRun, case_handle) -> None:
    (helper,) = (case_run.work_dir / "vpto").rglob("*.pto")
    loads = [line for line in helper.read_text().splitlines() if "pto.vmi.vload " in line]
    assert len(loads) == 2 and all("!pto.vmi.vreg<256xf8E4M3FN>" in line for line in loads)
    if case_handle is None:
        return
    # Reserve 0xff for the payload. The scale pattern shifts between groups
    # and includes NaN encodings, so compare the bytes without decoding them.
    records = torch.full((16, 288), 255, dtype=torch.uint8)
    records[:, 256:] = (torch.arange(512) % 255).reshape(16, 32).to(torch.uint8)
    actual = torch.full((2, 256), 255, dtype=torch.uint8)
    case_handle(records.view(torch.int8), actual)
    torch.testing.assert_close(actual, records[:, 256:].reshape(2, 256), rtol=0, atol=0)


def _repeat_block_program(dtype: pl.DataType):
    @pl.jit.incore
    def body(
        src: pl.Tensor[[1, 64], dtype], out: pl.Out[pl.Tensor[[2, 64], dtype]]
    ) -> pl.Tensor[[2, 64], dtype]:
        data = pl.reshape(pl.load(src, [0, 0], [1, 64], target_memory=pl.Mem.Vec), [64])
        dst = pl.tile.create([128], dtype, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            first = pl.reg.load(data, 0, lanes=64, repeat_block=True)
            # Exactly one 32-byte block remains at this offset.
            last = pl.reg.load(data, 56, lanes=64, repeat_block=True)
            dst = pl.reg.store(dst, 0, first)
            dst = pl.reg.store(dst, 64, last)
        pl.store(pl.reshape(dst, [2, 64]), [0, 0], out)
        return out

    @pl.jit
    def dispatch(
        src: pl.Tensor[[1, 64], dtype], out: pl.Out[pl.Tensor[[2, 64], dtype]]
    ) -> pl.Tensor[[2, 64], dtype]:
        return body(src, out)

    return dispatch


@pytest.mark.stages("compile")
@st.cases(
    st.case(_repeat_block_program(pl.FP32), name="reg_repeat_block_fp32"),
    st.case(_repeat_block_program(pl.UINT32), name="reg_repeat_block_uint32"),
)
def test_repeat_block_onboard(case_run: st.CaseRun, case_handle: Callable | None) -> None:
    (helper,) = (case_run.work_dir / "vpto").rglob("*.pto")
    loads = [line for line in helper.read_text().splitlines() if "pto.vlds " in line]
    assert len(loads) == 2 and all('dist = "BRC_BLK"' in line for line in loads)
    if case_handle is None:
        return
    # Distinct lanes distinguish block repetition from scalar or grouped broadcasts.
    # Viewing negative floats as UINT32 also exercises words with the high bit set.
    data = np.arange(64, dtype=np.float32) - 31.5
    if case_run.case.name == "reg_repeat_block_uint32":
        data = data.view(np.uint32)
    actual = torch.from_numpy(np.zeros((2, 64), dtype=data.dtype))
    case_handle(torch.from_numpy(data.reshape(1, 64)), actual)
    expected = np.tile(np.stack((data[:8], data[-8:])), (1, 8))
    np.testing.assert_array_equal(actual.numpy(), expected)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
