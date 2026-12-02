# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Cross-core FIFO wraparound kernel shared by codegen and numerical tests."""

from textwrap import indent

import pypto.language as pl


def make_c2v_receive_wrap(local_depth: int = 2):
    transfers = []
    for i in range(3):
        transfers.extend(
            [
                f"r{i}: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)",
                f"d{i} = pl.add(r{i}, r{i})",
                f"pl.tfree_to_aic(r{i})",
                f"out = pl.store(d{i}, [{16 * i}, 0], out)",
            ]
        )
    consumer = indent("\n".join(transfers), "        ")
    return pl.parse_program(f"""
@pl.program
class ReceiveWrap:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, x: pl.Tensor[[48, 16], pl.FP16]):
        peer = pl.import_peer_buffer(name="ring", peer_func="vector")
        pl.aic_initialize_pipe(peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024,
                               slot_num=3, local_slot_num={local_depth})
        values = pl.load(x, [0, 0], [16, 16])
        b = pl.load(x, [16, 0], [16, 16])
        c = pl.load(x, [32, 0], [16, 16])
        pl.tpush_to_aiv(pl.matmul(values, values), split=0)
        pl.tpush_to_aiv(pl.matmul(b, values), split=0)
        pl.tpush_to_aiv(pl.matmul(c, values), split=0)

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, out: pl.Out[pl.Tensor[[48, 16], pl.FP32]]) -> pl.Tensor[[48, 16], pl.FP32]:
        ring = pl.reserve_buffer(name="ring", size={local_depth * 1024}, base=4096)
        pl.aiv_initialize_pipe(ring, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024,
                               slot_num=3, local_slot_num={local_depth})
{consumer}
        return out

    @pl.function(type=pl.FunctionType.Group)
    def paired(self, x: pl.Tensor[[48, 16], pl.FP16],
               out: pl.Out[pl.Tensor[[48, 16], pl.FP32]]) -> pl.Tensor[[48, 16], pl.FP32]:
        self.cube(x)
        return self.vector(out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[48, 16], pl.FP16],
             out: pl.Out[pl.Tensor[[48, 16], pl.FP32]]) -> pl.Tensor[[48, 16], pl.FP32]:
        return self.paired(x, out)
""")
