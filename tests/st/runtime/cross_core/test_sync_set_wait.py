# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""On-board odd-shape V2C splits using explicit cross-core events.

Two AIV lanes partition a logical ``[5, K]`` tensor unevenly: lane 0 computes
rows ``[0:2]`` and lane 1 computes rows ``[2:5]``. Both write into one GM
transfer tensor and signal the same mode-2 event with ``sync_set``. One AIC
``sync_wait`` therefore completes only after both the 2-row and 3-row stores
have landed, after which Cube consumes the complete tensor. No ``tpush`` or
``tpop`` participates in the transfer or rendezvous.

The GM transfer is physically padded to 16 rows because AIC Mat/Acc tiles must
be box-aligned, while ``valid_shape`` keeps the logical payload at five rows.
The single ``pl.jit`` function is expanded into AIV and AIC kernels that share
one mixed-kernel launch argument layout.

The second case transposes the uneven partitioning idea to the trailing axis
of a larger logical ``[127, 255]`` tensor. The AIV lanes copy the left 127
columns and right 128 columns into the same padded GM tensor. After both lanes
signal the event, AIC consumes all 255 logical columns in a matrix multiply.
"""

import pypto.language as pl
import pytest
import torch
from harness import st

ROWS = 5
LANE0_ROWS = 2
LANE1_ROWS = ROWS - LANE0_ROWS
K = 16
N = 16
CUBE_PHYSICAL_ROWS = 16
V2C_EVENT_ID = 4
FFTS_WORKSPACE_ELEMENTS = 256

LR_ROWS = 127
LR_COLS = 255
LR_LEFT_COLS = 127
LR_RIGHT_COLS = LR_COLS - LR_LEFT_COLS
LR_LEFT_PHYSICAL_COLS = 128
LR_CUBE_ROWS = 128
LR_CUBE_COLS = 256
LR_OUTPUT_COLS = 16
LR_EVENT_ID = 5


@pl.jit
def sync_set_wait_odd_shape(
    a: pl.Tensor[[ROWS, K], pl.FP32],
    b: pl.Tensor[[ROWS, K], pl.FP32],
    weight: pl.Tensor[[K, N], pl.FP32],
    ffts_workspace: pl.Tensor[[FFTS_WORKSPACE_ELEMENTS], pl.INT64],
    transfer: pl.InOut[pl.Tensor[[CUBE_PHYSICAL_ROWS, K], pl.FP32]],
    output: pl.InOut[pl.Tensor[[CUBE_PHYSICAL_ROWS, N], pl.FP32]],
) -> None:
    """Uneven 2/3-row AIV split followed by one AIC consumer.

    ``output`` is ``InOut`` rather than ``Out`` because the kernel fills only the
    first ``ROWS`` rows of a ``CUBE_PHYSICAL_ROWS``-row tensor while the assertion
    compares the whole thing against a zero-filled golden. Those trailing rows
    come from the caller's buffer, so the kernel does depend on the incoming
    contents. A pure ``Out`` tensor is not staged to the device, which would
    leave them holding allocator garbage. The sibling
    ``sync_set_wait_odd_last_axis`` keeps ``Out``: it only ever asserts on
    ``output[:LR_ROWS]``, the region it actually writes.
    """
    for _ in pl.spmd(1, name_hint="sync_set_wait"):
        pl.system.set_ffts(ffts_workspace)
        for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            if aiv_id == 0:
                a_lane0: pl.Tile[[LANE0_ROWS, K], pl.FP32, pl.Mem.Vec] = pl.load(a, [0, 0], [LANE0_ROWS, K])
                b_lane0: pl.Tile[[LANE0_ROWS, K], pl.FP32, pl.Mem.Vec] = pl.load(b, [0, 0], [LANE0_ROWS, K])
                sum_lane0: pl.Tile[[LANE0_ROWS, K], pl.FP32, pl.Mem.Vec] = pl.add(a_lane0, b_lane0)
                pl.store(sum_lane0, [0, 0], transfer)
            else:
                a_lane1: pl.Tile[[LANE1_ROWS, K], pl.FP32, pl.Mem.Vec] = pl.load(
                    a, [LANE0_ROWS, 0], [LANE1_ROWS, K]
                )
                b_lane1: pl.Tile[[LANE1_ROWS, K], pl.FP32, pl.Mem.Vec] = pl.load(
                    b, [LANE0_ROWS, 0], [LANE1_ROWS, K]
                )
                sum_lane1: pl.Tile[[LANE1_ROWS, K], pl.FP32, pl.Mem.Vec] = pl.add(a_lane1, b_lane1)
                pl.store(sum_lane1, [LANE0_ROWS, 0], transfer)

            # Mode 2 is a V-to-C reduction: AIC unblocks only after both AIV
            # lanes have signalled, so the complete five-row GM tensor is ready.
            pl.system.sync_set(
                V2C_EVENT_ID,
                pipe=pl.PipeType.MTE3,
                ffts_mode=2,
                core_type=pl.KernelType.AIV,
            )

        pl.system.sync_wait(V2C_EVENT_ID, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
        transfer_mat: pl.Tile[
            [CUBE_PHYSICAL_ROWS, K],
            pl.FP32,
            pl.Mem.Mat,
            pl.TileView(valid_shape=[ROWS, K]),
        ] = pl.load(
            transfer,
            [0, 0],
            [CUBE_PHYSICAL_ROWS, K],
            valid_shape=[ROWS, K],
            target_memory=pl.Mem.Mat,
        )
        weight_mat: pl.Tile[[K, N], pl.FP32, pl.Mem.Mat] = pl.load(
            weight,
            [0, 0],
            [K, N],
            target_memory=pl.Mem.Mat,
        )
        transfer_left = pl.move(transfer_mat, target_memory=pl.Mem.Left)
        weight_right = pl.move(weight_mat, target_memory=pl.Mem.Right)
        result: pl.Tile[
            [CUBE_PHYSICAL_ROWS, N],
            pl.FP32,
            pl.Mem.Acc,
            pl.TileView(valid_shape=[ROWS, N]),
        ] = pl.matmul(transfer_left, weight_right)
        output = pl.store(result, [0, 0], output)


@pl.jit
def sync_set_wait_odd_last_axis(
    input_tensor: pl.Tensor[[LR_ROWS, LR_COLS], pl.FP16],
    weight: pl.Tensor[[LR_CUBE_COLS, LR_OUTPUT_COLS], pl.FP16],
    ffts_workspace: pl.Tensor[[FFTS_WORKSPACE_ELEMENTS], pl.INT64],
    transfer: pl.InOut[pl.Tensor[[LR_CUBE_ROWS, LR_CUBE_COLS], pl.FP16]],
    output: pl.Out[pl.Tensor[[LR_CUBE_ROWS, LR_OUTPUT_COLS], pl.FP32]],
) -> None:
    """Copy an odd trailing axis as explicit 127/128 left/right AIV shards."""
    for _ in pl.spmd(1, name_hint="sync_set_wait_odd_last_axis"):
        pl.system.set_ffts(ffts_workspace)
        # NONE preserves the explicitly uneven shard widths. Automatic
        # LEFT_RIGHT splitting assumes equal physical halves and therefore
        # cannot represent a 127/128 partition without padding the payload.
        for aiv_id in pl.split_aiv(2, mode=pl.SplitMode.NONE):
            if aiv_id == 0:
                left: pl.Tile[
                    [LR_ROWS, LR_LEFT_PHYSICAL_COLS],
                    pl.FP16,
                    pl.Mem.Vec,
                    pl.TileView(valid_shape=[LR_ROWS, LR_LEFT_COLS]),
                ] = pl.load(
                    input_tensor,
                    [0, 0],
                    [LR_ROWS, LR_LEFT_PHYSICAL_COLS],
                    valid_shape=[LR_ROWS, LR_LEFT_COLS],
                )
                pl.store(left, [0, 0], transfer)
            else:
                right: pl.Tile[[LR_ROWS, LR_RIGHT_COLS], pl.FP16, pl.Mem.Vec] = pl.load(
                    input_tensor,
                    [0, LR_LEFT_COLS],
                    [LR_ROWS, LR_RIGHT_COLS],
                )
                pl.store(right, [0, LR_LEFT_COLS], transfer)

            pl.system.sync_set(
                LR_EVENT_ID,
                pipe=pl.PipeType.MTE3,
                ffts_mode=2,
                core_type=pl.KernelType.AIV,
            )

        pl.system.sync_wait(LR_EVENT_ID, pipe=pl.PipeType.MTE2, core_type=pl.KernelType.AIC)
        transfer_mat: pl.Tile[
            [LR_CUBE_ROWS, LR_CUBE_COLS],
            pl.FP16,
            pl.Mem.Mat,
            pl.TileView(valid_shape=[LR_ROWS, LR_COLS]),
        ] = pl.load(
            transfer,
            [0, 0],
            [LR_CUBE_ROWS, LR_CUBE_COLS],
            valid_shape=[LR_ROWS, LR_COLS],
            target_memory=pl.Mem.Mat,
        )
        weight_mat = pl.load(
            weight,
            [0, 0],
            [LR_CUBE_COLS, LR_OUTPUT_COLS],
            valid_shape=[LR_COLS, LR_OUTPUT_COLS],
            target_memory=pl.Mem.Mat,
        )
        transfer_left = pl.move(transfer_mat, target_memory=pl.Mem.Left)
        weight_right = pl.move(weight_mat, target_memory=pl.Mem.Right)
        result: pl.Tile[
            [LR_CUBE_ROWS, LR_OUTPUT_COLS],
            pl.FP32,
            pl.Mem.Acc,
            pl.TileView(valid_shape=[LR_ROWS, LR_OUTPUT_COLS]),
        ] = pl.matmul(transfer_left, weight_right)
        output = pl.store(result, [0, 0], output)


def _odd_shape_case():
    """Synchronize one 2/3-row two-AIV GM write with one AIC wait.

    ``output`` is ``InOut``, so the whole 16-row tensor is compared: the kernel
    fills the first ``ROWS`` and the rest must keep its staged zeros. ``transfer``
    is an unchecked GM staging output marked NaN (don't-care) in the golden.
    """

    def _draw_odd_shape() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(0)
        return (
            torch.randn((ROWS, K), dtype=torch.float32, generator=gen),
            torch.randn((ROWS, K), dtype=torch.float32, generator=gen),
            torch.randn((K, N), dtype=torch.float32, generator=gen),
        )

    def golden(tensors):
        expected = torch.zeros_like(tensors["output"])
        expected[:ROWS] = torch.matmul(tensors["a"] + tensors["b"], tensors["weight"])
        return {"output": expected, "transfer": torch.full_like(tensors["transfer"], float("nan"))}

    return st.case(
        sync_set_wait_odd_shape,
        inputs={
            ("a", "b", "weight"): _draw_odd_shape,
            "ffts_workspace": st.zeros((FFTS_WORKSPACE_ELEMENTS,), torch.int64),
            "transfer": st.zeros((CUBE_PHYSICAL_ROWS, K), torch.float32),
            "output": st.zeros((CUBE_PHYSICAL_ROWS, N), torch.float32),
        },
        name="sync_set_wait_odd_shape",
        golden=golden,
        rtol=1e-3,
        atol=1e-3,
    )


def _odd_last_axis_case():
    """Synchronize explicit 127/128-column AIV shards before AIC consumes them."""

    def _draw_odd_last_axis() -> tuple[torch.Tensor, torch.Tensor]:
        gen = torch.Generator().manual_seed(1)
        return (
            torch.randn((LR_ROWS, LR_COLS), dtype=torch.float16, generator=gen),
            torch.randn((LR_CUBE_COLS, LR_OUTPUT_COLS), dtype=torch.float16, generator=gen),
        )

    def golden(tensors):
        expected = torch.full_like(tensors["output"], float("nan"))
        expected[:LR_ROWS] = torch.matmul(
            tensors["input_tensor"].float(), tensors["weight"][:LR_COLS].float()
        )
        return {"output": expected, "transfer": torch.full_like(tensors["transfer"], float("nan"))}

    return st.case(
        sync_set_wait_odd_last_axis,
        inputs={
            ("input_tensor", "weight"): _draw_odd_last_axis,
            "ffts_workspace": st.zeros((FFTS_WORKSPACE_ELEMENTS,), torch.int64),
            # Keep transfer padding non-zero (ones) to expose accidental inclusion of
            # transfer column 255 in the logical K=255 contraction.
            "transfer": st.ones((LR_CUBE_ROWS, LR_CUBE_COLS), torch.float16),
            "output": st.zeros((LR_CUBE_ROWS, LR_OUTPUT_COLS), torch.float32),
        },
        name="sync_set_wait_odd_last_axis",
        golden=golden,
        rtol=1e-3,
        atol=1e-3,
    )


@pytest.mark.platforms("a2a3")
@st.cases(_odd_shape_case(), _odd_last_axis_case())
def test_sync_set_wait_on_board(case_run):
    """Explicit cross-core sync event system test."""
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
