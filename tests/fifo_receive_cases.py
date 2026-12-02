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


def make_c2v_receive_wrap(
    local_depth: int = 2,
    *,
    messages: int = 3,
    base: int | None = 4096,
    event: str | None = None,
    late_read: bool = False,
):
    rows = 16 * messages
    placement = "" if base is None else f", base={base}"
    producer = indent(
        "\n".join(
            [f"x{i} = pl.load(x, [{16 * i}, 0], [16, 16])" for i in range(messages)]
            + [f"pl.tpush_to_aiv(pl.matmul(x{i}, x0), split=0)" for i in range(messages)]
        ),
        "        ",
    )
    transfers = []
    if event:
        transfers.extend(
            [
                f"pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, {event})",
                f"pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, {event})",
            ]
        )
    for i in range(messages):
        transfers.append(f"r{i}: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec] = pl.tpop_from_aic(split=0)")
        # Holding slot 1 until after receive 2 exercises a reader that the
        # drain before receive 2 cannot retire.
        if late_read and i == 1:
            continue
        for index in [1, 2] if late_read and i == 2 else [i]:
            transfers.extend(
                [
                    f"d{index} = pl.add(r{index}, r{index})",
                    f"pl.tfree_to_aic(r{index})",
                    f"out = pl.store(d{index}, [{16 * index}, 0], out)",
                ]
            )
    consumer = indent("\n".join(transfers), "        ")
    return pl.parse_program(f"""
@pl.program
class ReceiveWrap:
    @pl.function(type=pl.FunctionType.AIC)
    def cube(self, x: pl.Tensor[[{rows}, 16], pl.FP16]):
        peer = pl.import_peer_buffer(name="ring", peer_func="vector")
        pl.aic_initialize_pipe(peer, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024,
                               slot_num={messages}, local_slot_num={local_depth})
{producer}

    @pl.function(type=pl.FunctionType.AIV)
    def vector(self, out: pl.Out[pl.Tensor[[{rows}, 16], pl.FP32]]) -> pl.Tensor[[{rows}, 16], pl.FP32]:
        ring = pl.reserve_buffer(name="ring", size={local_depth * 1024}{placement})
        pl.aiv_initialize_pipe(ring, pl.const(0, pl.INT32), dir_mask=1, slot_size=1024,
                               slot_num={messages}, local_slot_num={local_depth})
{consumer}
        return out

    @pl.function(type=pl.FunctionType.Group)
    def paired(self, x: pl.Tensor[[{rows}, 16], pl.FP16],
               out: pl.Out[pl.Tensor[[{rows}, 16], pl.FP32]]) -> pl.Tensor[[{rows}, 16], pl.FP32]:
        self.cube(x)
        return self.vector(out)

    @pl.function(type=pl.FunctionType.Orchestration)
    def main(self, x: pl.Tensor[[{rows}, 16], pl.FP16],
             out: pl.Out[pl.Tensor[[{rows}, 16], pl.FP32]]) -> pl.Tensor[[{rows}, 16], pl.FP32]:
        return self.paired(x, out)
""")
