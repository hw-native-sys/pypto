# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""RFC 4023 W13 projection on A5. Expose both FIFO outputs before SwiGLU.

Each writer decodes its own packed FP4 packet into an NZ UB tile. The BF16
carrier is an alias of the decoded bytes. The Cube reads the same bytes as
FP8 and performs 80 MX products per lane using unit E8M0 scales.
"""

import pypto.language as pl
import pytest
import torch
from harness import st

K = 5120
M = 16
GROUPS = K // 32
PACKETS = K // 128
RING_BYTES = 320 * 1024


@pl.jit.inline(auto_scope=False)
def _receive(lane: pl.Scalar[pl.INDEX], out: pl.Tensor, width: pl.constexpr, received: pl.constexpr):
    # Consume FIFO data on V before TFREE. MTE3 can still be writing to
    # GM when the next window reuses the slot. Keep the full FP32 bits.
    if width == 64:
        if lane == 0:
            for result in pl.unroll(2):
                v = pl.system.tpop_from_aic(shape=[M, 64], dtype=pl.FP32, split=0, id=2)
                out = pl.store(pl.tile.adds(v, 0.0), [result * M, 0], out)
                pl.system.tfree_to_aic(v, id=2)
    else:
        for result in pl.unroll(2):
            tile = pl.system.tpop_from_aic(shape=[M, received], dtype=pl.FP32, split=2, id=1)
            out = pl.store(pl.tile.adds(tile, 0.0), [result * M, lane * received], out)
            pl.system.tfree_to_aic(tile, id=1)
        if width == 320:
            for result in pl.unroll(2):
                last = pl.system.tpop_from_aic(shape=[M, 64], dtype=pl.FP32, split=2, id=1)
                if lane == 1:
                    out = pl.store(pl.tile.adds(last, 0.0), [result * M, width - 64], out)
                pl.system.tfree_to_aic(last, id=1)
    return out


def _projection(width: int, draft: bool, late: int, split_views: bool):
    pitch = width * 128 // 2
    slot = M * (256 if draft else 384) * 4
    result_bytes = 2 * slot
    # Add 32 KiB of live private Mat storage in the skewed cases.
    extent = K + (2048 if late >= 0 else 0)
    prefix = 4096 if split_views or late >= 0 else 0
    up_offset = prefix + RING_BYTES // 2
    capacity = RING_BYTES + prefix
    dst_cols = 640 if split_views else 1280
    received = min(256, width) // 2

    @pl.jit.inline(auto_scope=False)
    def push(gate: pl.Tile[[M, width], pl.FP32, pl.Mem.Acc], up: pl.Tile[[M, width], pl.FP32, pl.Mem.Acc]):
        if width == 64:
            pl.system.tpush_to_aiv(gate, split=0, id=2)
            pl.system.tpush_to_aiv(up, split=0, id=2)
        elif width == 320:
            pl.system.tpush_to_aiv(pl.tile.slice(gate, [M, 256], [0, 0]), split=2, id=1)
            pl.system.tpush_to_aiv(pl.tile.slice(up, [M, 256], [0, 0]), split=2, id=1)
            # The final 128-column push overlaps the main result by 64 columns.
            pl.system.tpush_to_aiv(pl.tile.slice(gate, [M, 128], [0, 192]), split=2, id=1)
            pl.system.tpush_to_aiv(pl.tile.slice(up, [M, 128], [0, 192]), split=2, id=1)
        else:
            pl.system.tpush_to_aiv(gate, split=2, id=1)
            pl.system.tpush_to_aiv(up, split=2, id=1)

    @pl.jit.incore(level=pl.Level.AIC)
    def cube(x: pl.Tensor, sx: pl.Tensor, sw: pl.Tensor):
        pl.func_attr({"split_aiv": True})
        weights: pl.Ptr = pl.system.reserve_buffer(name="weights", size=capacity)
        w = pl.tile.from_buffer(weights, [128, 2560], pl.FP8E4M3FN, byte_offset=prefix)
        results = pl.system.import_peer_buffer(name="results", peer_func="vector")
        pl.system.aic_initialize_pipe(results, dir_mask=1, slot_size=slot, slot_num=2, id=1)
        if draft:
            short = pl.system.import_peer_buffer(name="short", peer_func="vector")
            pl.system.aic_initialize_pipe(short, dir_mask=1, slot_size=4096, slot_num=2, id=2)
        pl.system.set_intra_block(14, pipe=pl.PipeType.MTE1)
        pl.system.set_intra_block(30, pipe=pl.PipeType.MTE1)
        a = pl.load(x, [0, 0], [M, extent], target_memory=pl.Mem.Mat)
        sa = pl.load(
            pl.tensor.view(sx, [M, GROUPS], layout=pl.MX_A_ZZ), [0, 0], [M, GROUPS], target_memory=pl.Mem.Mat
        )
        sb = pl.load(
            pl.tensor.view(sw, [GROUPS, width], layout=pl.MX_B_NN),
            [0, 0],
            [GROUPS, width],
            target_memory=pl.Mem.Mat,
        )
        gate = pl.tile.create([M, width], pl.FP32, target_memory=pl.Mem.Acc)
        up = pl.tile.create([M, width], pl.FP32, target_memory=pl.Mem.Acc)
        for batch in pl.range(PACKETS // 4):
            for bank in pl.unroll(2):
                for part in pl.unroll(4):
                    k = (batch * 8 + bank * 4 + part) * 64
                    lhs = pl.tile.extract(a, 0, k, [M, 64], target_memory=pl.Mem.Left)
                    ls = pl.tile.extract(sa, 0, k // 32, [M, 2], target_memory=pl.Mem.LeftScale)
                    for lane in pl.unroll(2):
                        if part == 0:
                            pl.system.wait_intra_block(
                                pl.cast(4 + lane * 16 + bank, pl.INT32), pipe=pl.PipeType.MTE1
                            )
                        rhs: pl.Tile[
                            [64, width], pl.FP8E4M3FN, pl.MemRef("rhs", slots=2)[lane], pl.Mem.Right
                        ] = pl.tile.extract(
                            w,
                            (part % 2) * 64,
                            (lane * 4 + bank * 2 + part // 2) * 320,
                            [64, width],
                            target_memory=pl.Mem.Right,
                        )
                        if part == 3:
                            pl.system.set_intra_block(
                                pl.cast(6 + lane * 16 + bank, pl.INT32), pipe=pl.PipeType.MTE1
                            )
                        rs = pl.tile.extract(sb, k // 32, 0, [2, width], target_memory=pl.Mem.RightScale)
                        if lane == 0:
                            if k == 0:
                                gate = pl.matmul_mx(lhs, ls, rhs, rs)
                            else:
                                gate = pl.matmul_mx_acc(gate, lhs, ls, rhs, rs)
                        elif k == 0:
                            up = pl.matmul_mx(lhs, ls, rhs, rs)
                        else:
                            up = pl.matmul_mx_acc(up, lhs, ls, rhs, rs)
        push(gate, up)

    @pl.jit.incore(level=pl.Level.AIV)
    def vector(packed: pl.Tensor, lut: pl.Tensor, out: pl.Out[pl.Tensor]):
        pl.func_attr({"split_aiv": True, "dual_aiv_dispatch": True})
        peer: pl.Ptr = pl.system.import_peer_buffer(name="weights", peer_func="cube")
        dst = pl.tile.from_buffer(peer, [128, dst_cols], pl.BF16, byte_offset=prefix)
        if split_views:
            # The writers use disjoint halves of one reservation. The Cube
            # still reads both lanes through one full-width FP8 descriptor.
            up_dst = pl.tile.from_buffer(peer, [128, 640], pl.BF16, byte_offset=up_offset)
        results = pl.system.reserve_buffer(name="results", size=result_bytes)
        pl.system.aiv_initialize_pipe(results, dir_mask=1, slot_size=slot, slot_num=2, id=1)
        if draft:
            short = pl.system.reserve_buffer(name="short", size=8192)
            pl.system.aiv_initialize_pipe(short, dir_mask=1, slot_size=4096, slot_num=2, id=2)
        pl.system.wait_intra_block(14, pipe=pl.PipeType.MTE3)
        lane = pl.tile.get_subblock_idx()
        tables = pl.reshape(pl.load(lut, [0, 0], [1, 512], target_memory=pl.Mem.Vec), [512])
        for batch in pl.range(PACKETS // 4):
            for bank in pl.unroll(2):
                if batch > 0:
                    pl.system.wait_intra_block(pl.cast(6 + bank, pl.INT32), pipe=pl.PipeType.MTE3)
                if late >= 0:
                    if lane == late:
                        for _ in pl.range(16):
                            pl.system.barrier(pipe=pl.PipeType.ALL, core_type=pl.KernelType.AIV)
                for packet in pl.unroll(2):
                    row = lane * PACKETS + batch * 4 + bank * 2 + packet
                    raw = pl.reshape(pl.load(packed, [row, 0], [1, pitch], target_memory=pl.Mem.Vec), [pitch])
                    decoded: pl.Tile[
                        [129 * width], pl.UINT8, pl.MemRef("nz", slots=2)[packet], pl.Mem.Vec
                    ] = pl.tile.create([129 * width], pl.UINT8, target_memory=pl.Mem.Vec)
                    with pl.reg_scope():
                        mask = pl.reg.full_mask(lanes=256)
                        lo = pl.reg.load(tables, 0, lanes=256)
                        hi = pl.reg.load(tables, 256, lanes=256)
                        for block in pl.hardware_loop(width // 32):
                            for cell in pl.unroll(8):
                                codes = pl.reg.load(raw, block * 2048 + cell * 256, lanes=256)
                                pos = block * (129 * 32) + cell * 512
                                _low = pl.reg.store(decoded, pos, pl.reg.gather_lanes(lo, codes), mask)
                                _high = pl.reg.store(decoded, pos + 256, pl.reg.gather_lanes(hi, codes), mask)
                    carrier: pl.Tile[
                        [128, width // 2],
                        pl.BF16,
                        pl.MemRef("nz", slots=2)[packet],
                        pl.Mem.Vec,
                        pl.TileView(
                            blayout=pl.TileLayout.col_major,
                            slayout=pl.TileLayout.row_major,
                            fractal=512,
                            compact=pl.CompactMode.row_plus_one,
                        ),
                    ] = pl.tile.create([128, width // 2], pl.BF16, target_memory=pl.Mem.Vec)
                    if lane == 0:
                        dst = pl.tile.assemble(dst, carrier, [0, bank * 320 + packet * 160])
                    elif split_views:
                        up_dst = pl.tile.assemble(up_dst, carrier, [0, bank * 320 + packet * 160])
                    else:
                        dst = pl.tile.assemble(dst, carrier, [0, 640 + bank * 320 + packet * 160])
                pl.system.set_intra_block(pl.cast(4 + bank, pl.INT32), pipe=pl.PipeType.MTE3)
        for bank in pl.unroll(2):
            pl.system.wait_intra_block(pl.cast(6 + bank, pl.INT32), pipe=pl.PipeType.MTE3)
        return _receive(lane, out, width, received)

    @pl.jit.incore(level=pl.Level.CORE_GROUP)
    def group(
        x: pl.Tensor, sx: pl.Tensor, sw: pl.Tensor, packed: pl.Tensor, lut: pl.Tensor, out: pl.Out[pl.Tensor]
    ):
        cube(x, sx, sw)
        return vector(packed, lut, out)

    @pl.jit(auto_scope=False)
    def w13(
        x: pl.Tensor[[M, extent], pl.FP8E4M3FN],
        sx: pl.Tensor[[1, M * GROUPS], pl.FP8E8M0],
        sw: pl.Tensor[[1, GROUPS * width], pl.FP8E8M0],
        packed: pl.Tensor[[2 * PACKETS, pitch], pl.UINT8],
        lut: pl.Tensor[[1, 512], pl.UINT8],
        out: pl.Out[pl.Tensor[[2 * M, width], pl.FP32]],
    ):
        with pl.spmd(1):
            group(x, sx, sw, packed, lut, out)
        return out

    return w13


def _compare_bits(actual, expected):
    torch.testing.assert_close(
        actual["out"].view(torch.int32), expected["out"].view(torch.int32), rtol=0, atol=0
    )


def _case(width: int, draft: bool, late: int = -1, *, split_views: bool = False):
    # Generate independent signed E2M1 weights. All products and partial sums
    # are multiples of 1/2 within the exact range of float32.
    def decode_table():
        values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
        return torch.cat((values, -values))

    def inputs():
        table = decode_table()
        rng = torch.Generator().manual_seed(4023 + width)
        x = torch.randint(-2, 3, (M, K), generator=rng).to(torch.float8_e4m3fn)
        if late >= 0:
            x = torch.nn.functional.pad(x.float(), (0, 2048)).to(torch.float8_e4m3fn)
        return {
            "x": x,
            "sx": torch.full((1, M * GROUPS), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            "sw": torch.full((1, GROUPS * width), 127, dtype=torch.uint8).view(torch.float8_e8m0fnu),
            "packed": torch.randint(256, (2 * PACKETS, width * 64), generator=rng, dtype=torch.uint8),
            "lut": torch.cat([table[torch.arange(256) % 16], table[torch.arange(256) // 16]])
            .to(torch.float8_e4m3fn)
            .view(torch.uint8)
            .reshape(1, 512),
            "out": torch.full((2 * M, width), float("nan")),
        }

    def golden(tensors):
        table = decode_table()
        data = tensors["packed"].long()
        # Each nibble plane is half of a 16x32 NZ fractal.
        planes = data.reshape(2, PACKETS, width // 32, 8, 8, 32)
        codes = torch.cat((planes & 15, planes >> 4), dim=-2)
        weights = table[codes].permute(0, 1, 3, 4, 2, 5).reshape(2, K, width)
        act = tensors["x"][:, :K].float()
        return torch.cat((act @ weights[0], act @ weights[1]))

    variant = "_split_views" if split_views else f"_delay_aiv{late}" if late >= 0 else ""
    return st.case(
        _projection(width, draft, late, split_views),
        inputs=inputs,
        golden=golden,
        name=f"w13_{'draft' if draft else 'regular'}_{width}{variant}",
        compare=_compare_bits,
    )


@pytest.mark.platforms("a5")
@pytest.mark.compile(enable_buffer_ir=False)
@st.cases(
    _case(64, True),
    _case(128, True),
    _case(256, True),
    _case(320, True),
    _case(256, False),
    _case(320, False),
    _case(320, False, 0),
    _case(320, False, 1),
    _case(320, False, split_views=True),
)
def test_w13_shared_mat(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--forked", "--platform=a5"])
