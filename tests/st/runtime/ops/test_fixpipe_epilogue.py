# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Runtime st for the FIXPIPE epilogue (``pre_quant`` / ``pre_relu``).

The cube's fix-pipe can multiply an accumulator by an FP32 scale and apply ReLU
while it drains L0C. Every other layer of coverage for this checks a *description*
of that: the unit tests assert emitted ``.pto`` text, ptoas assembles it, and the
dtype tables are transcribed from pto-isa. None of them executes the instruction.
These cases do, and they pin the three claims that cannot be checked any other
way:

1. **The scale reaches the hardware with the value the author wrote.**
   ``EncodeFixpipePreQuant`` packs it as the FP32 bit pattern in the low 32 bits
   of a configuration register. A wrong layout still assembles and still runs --
   it just multiplies by something else.

2. **The ReLU runs on the accumulator, ahead of the scale** -- the pair is
   ``maximum(tile, 0) * scale``, not ``maximum(tile * scale, 0)``. pto-isa calls
   it ``ReluPreMode`` for that reason. The two are the same function for every
   ``scale > 0``, so only ``acc_to_gm_negative_scale`` separates them: with
   ``s < 0`` they disagree at **every** element (one keeps the originally
   *positive* entries and negates them, the other keeps the negative ones), and
   that case is what measured the order in the first place -- the first version
   of this file asserted the opposite and the device said no.

3. **The conversion and atomic addition use the GM destination dtype.**
   The INT32-to-FP16 conversion saturates at the finite FP16 limits. A5
   FP32-to-FP32 can overflow to infinity. The A5 atomic cases cover both
   scalar and per-column controls and start with nonzero GM contents.

The Acc-to-Mat score-reduction chain writes an INT32 accumulator to an FP16
L1 tile using ``pto.tinsert`` and consumes it with a second Cube matmul.
Each case declares the hardware or simulator profiles it covers.
"""

import pypto.language as pl
import pytest
import torch
from harness import st

M = 128
N = 128
K = 64
H = 32

# 2**-10 -- exactly representable, and the constant CANN writes with
# `SetFixpipePreQuantFlag` for this kernel family (FP32 word 0x3A800000).
SCALE = 1.0 / 1024
# Deliberately not a power of two, so a truncated or re-rounded scale shows up.
SCALE_INEXACT = 0.003
# The order discriminator; see the module docstring.
SCALE_NEGATIVE = -1.0 / 512

FP16_MAX = 65504.0


# ---------------------------------------------------------------------------
# Kernels -- Acc -> GM (pto.tstore)
# ---------------------------------------------------------------------------


@pl.jit
def score_dequant_relu_to_gm(k: pl.Tensor, q: pl.Tensor, out: pl.Out[pl.Tensor]):
    """The same epilogue on the direct-to-GM writeback."""
    with pl.at(level=pl.Level.CORE_GROUP):
        k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
        q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(
            pl.tile.move(k_mat, target_memory=pl.Mem.Left),
            pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
        )
        pl.tile.store(acc, [0, 0], out, pre_quant=SCALE, pre_relu=True)
    return out


@pl.jit
def score_negative_scale_to_gm(k: pl.Tensor, q: pl.Tensor, out: pl.Out[pl.Tensor]):
    """A **negative** scale: the case that pins ReLU-before-scale.

    ``relu(x) * s`` keeps the entries that were positive before scaling and
    negates them; ``relu(x * s)`` keeps the negative ones and leaves them
    positive. The two disagree at every element, so this cannot pass under a
    swapped order -- and it is what established the real one.
    """
    with pl.at(level=pl.Level.CORE_GROUP):
        k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
        q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(
            pl.tile.move(k_mat, target_memory=pl.Mem.Left),
            pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
        )
        pl.tile.store(acc, [0, 0], out, pre_quant=SCALE_NEGATIVE, pre_relu=True)
    return out


@pl.jit
def score_inexact_scale_no_relu_to_gm(k: pl.Tensor, q: pl.Tensor, out: pl.Out[pl.Tensor]):
    """``pre_quant`` with no activation, and a scale that is not a power of two.

    Isolates the scale from the ReLU, and makes the packed FP32 word carry a
    full mantissa -- a truncated or re-rounded encoding shows up here, where
    ``SCALE``'s ``0x3A800000`` would survive several wrong layouts unharmed.
    """
    with pl.at(level=pl.Level.CORE_GROUP):
        k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
        q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(
            pl.tile.move(k_mat, target_memory=pl.Mem.Left),
            pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
        )
        pl.tile.store(acc, [0, 0], out, pre_quant=SCALE_INEXACT)
    return out


@pl.jit
def score_dequant_saturates_to_gm(k: pl.Tensor, q: pl.Tensor, out: pl.Out[pl.Tensor]):
    """A scale large enough that the dequantized value leaves the FP16 range.

    ``DEQF16`` clamps to +/-FP16_MAX; an ordinary ``pl.cast`` to FP16 would
    produce an infinity here instead.
    """
    with pl.at(level=pl.Level.CORE_GROUP):
        k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
        q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(
            pl.tile.move(k_mat, target_memory=pl.Mem.Left),
            pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
        )
        pl.tile.store(acc, [0, 0], out, pre_quant=4096.0, pre_relu=True)
    return out


# ---------------------------------------------------------------------------
# Kernels -- Acc -> Mat
# ---------------------------------------------------------------------------


def _scaled_mat_program(use_move):
    @pl.jit
    def score_dequant_relu_to_mat(k: pl.Tensor, q: pl.Tensor, w: pl.Tensor, out: pl.Out[pl.Tensor]):
        """Scaled/ReLU INT32 L0C -> FP16 L1, followed by an FP16 matmul."""
        with pl.at(level=pl.Level.CORE_GROUP):
            k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
            q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(
                pl.tile.move(k_mat, target_memory=pl.Mem.Left),
                pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
            )
            if use_move:
                score_mat = pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=SCALE, pre_relu=True)
            else:
                score_mat = pl.tile.create([M, N], pl.FP16, target_memory=pl.Mem.Mat)
                score_mat = pl.tile.assemble(score_mat, acc, [0, 0], pre_quant=SCALE, pre_relu=True)
            w_mat = pl.tile.load(w, [0, 0], [N, H], target_memory=pl.Mem.Mat)
            y = pl.tile.matmul(
                pl.tile.move(score_mat, target_memory=pl.Mem.Left),
                pl.tile.move(w_mat, target_memory=pl.Mem.Right),
            )
            pl.tile.store(y, [0, 0], out)
        return out

    return score_dequant_relu_to_mat


def _runtime_move_program(unsigned_word, dst_dtype=pl.FP16, constant_word=False):
    word_dtype = pl.UINT64 if unsigned_word else pl.INT64

    @pl.jit
    def runtime_scaled_move(x: pl.Tensor, ident: pl.Tensor, controls: pl.Tensor, out: pl.Out[pl.Tensor]):
        with pl.at(level=pl.Level.CORE_GROUP):
            lhs = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            rhs = pl.tile.load(ident, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(pl.tile.move(lhs, pl.Mem.Left), pl.tile.move(rhs, pl.Mem.Right))
            if constant_word:
                scale = pl.const(0x3E800000, word_dtype)
            else:
                scale = pl.tensor.read(controls, [0])
                if unsigned_word:
                    scale = pl.cast(scale, pl.UINT64)
            mat = pl.tile.move(acc, pl.Mem.Mat, dtype=dst_dtype, pre_quant=scale)
            result = pl.tile.matmul(pl.tile.move(mat, pl.Mem.Left), pl.tile.move(mat, pl.Mem.Right))
            pl.tile.store(result, [0, 0], out)
        return out

    return runtime_scaled_move


def _runtime_move_case(dtype, *, constant_word=False):
    word_dtype = torch.float32 if dtype == torch.float32 else torch.int64
    return st.case(
        _runtime_move_program(dtype == torch.uint64, constant_word=constant_word),
        inputs={
            "x": st.tensor(
                (32, 32),
                torch.int8,
                init=lambda: (torch.arange(32 * 32).reshape(32, 32) % 7 - 3).to(torch.int8),
            ),
            "ident": st.tensor((32, 32), torch.int8, init=lambda: torch.eye(32, dtype=torch.int8)),
            "controls": st.tensor(
                (1,),
                word_dtype,
                init=lambda dt=dtype: (
                    torch.tensor([0.25], dtype=torch.float32)
                    if dt == torch.float32
                    else torch.tensor([0.25], dtype=torch.float32).view(torch.int32).long()
                ),
            ),
            "out": st.zeros((32, 32), torch.float32),
        },
        name=f"{'literal' if constant_word else 'runtime'}_tmov_{dtype}",
        golden=lambda tensors: (tensors["x"].float() * 0.25) @ (tensors["x"].float() * 0.25),
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(*[_runtime_move_case(dtype) for dtype in (torch.float32, torch.int64, torch.uint64)])
def test_runtime_scaled_move(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(*[_runtime_move_case(dtype, constant_word=True) for dtype in (torch.int64, torch.uint64)])
def test_packed_constant_move(case_run):
    case_run.assert_passed()


def _scaled_move_dtype_case(src_dtype, dst_dtype, out_dtype):
    return st.case(
        _runtime_move_program(False, dst_dtype),
        inputs={
            "x": st.tensor(
                (32, 32),
                src_dtype,
                init=lambda dt=src_dtype: (torch.arange(32 * 32).reshape(32, 32) % 7 - 3).to(dt),
            ),
            "ident": st.tensor((32, 32), src_dtype, init=lambda dt=src_dtype: torch.eye(32, dtype=dt)),
            "controls": st.tensor((1,), torch.float32, init=lambda: torch.tensor([2.0])),
            "out": st.zeros((32, 32), out_dtype),
        },
        name=f"scaled_move_{src_dtype}_to_{dst_dtype}",
        golden=lambda tensors, odt=out_dtype: ((tensors["x"].float() * 2) @ (tensors["x"].float() * 2)).to(
            odt
        ),
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(_scaled_move_dtype_case(torch.float16, pl.INT8, torch.int32))
def test_scaled_move_fp32_acc_to_int8(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a5")
@st.cases(_scaled_move_dtype_case(torch.int8, pl.BF16, torch.float32))
def test_scaled_move_int32_acc_to_bf16(case_run):
    case_run.assert_passed()


@pl.jit
def score_dequant_relu_extract_window(
    k: pl.Tensor, q: pl.Tensor, w: pl.Tensor, coefficient: pl.Tensor, out: pl.Out[pl.Tensor]
):
    """Extract a scaled, non-origin window and consume the resulting FP16 L1 tile."""
    with pl.at(level=pl.Level.CORE_GROUP):
        k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
        q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(
            pl.tile.move(k_mat, target_memory=pl.Mem.Left),
            pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
        )
        source = pl.tile.slice(acc, [M // 2, N // 2], [16, 32])
        score_mat = pl.tile.extract(
            source,
            0,
            0,
            [M // 2, N // 2],
            target_memory=pl.Mem.Mat,
            dtype=pl.FP16,
            pre_quant=pl.tensor.read(coefficient, [0]),
            pre_relu=True,
        )
        w_mat = pl.tile.load(w, [0, 0], [N // 2, H], target_memory=pl.Mem.Mat)
        y = pl.tile.matmul(
            pl.tile.move(score_mat, target_memory=pl.Mem.Left),
            pl.tile.move(w_mat, target_memory=pl.Mem.Right),
        )
        pl.tile.store(y, [0, 0], out)
    return out


@pl.jit
def matmul_relu_to_mat(a: pl.Tensor, b: pl.Tensor, e: pl.Tensor, out: pl.Out[pl.Tensor]):
    """``relu(a @ b) @ e`` with the ReLU on the cube and no scale at all.

    ``pre_relu`` without ``pre_quant`` attaches to the ordinary FP32 -> BF16
    writeback, a different instruction form from the quantizing one above.
    """
    with pl.at(level=pl.Level.CORE_GROUP):
        a_mat = pl.tile.load(a, [0, 0], [M, K], target_memory=pl.Mem.Mat)
        b_mat = pl.tile.load(b, [0, 0], [K, N], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(
            pl.tile.move(a_mat, target_memory=pl.Mem.Left),
            pl.tile.move(b_mat, target_memory=pl.Mem.Right),
        )
        s_mat = pl.tile.create([M, N], pl.BF16, target_memory=pl.Mem.Mat)
        s_mat = pl.tile.assemble(s_mat, acc, [0, 0], pre_relu=True)
        e_mat = pl.tile.load(e, [0, 0], [N, H], target_memory=pl.Mem.Mat)
        y = pl.tile.matmul(
            pl.tile.move(s_mat, target_memory=pl.Mem.Left),
            pl.tile.move(e_mat, target_memory=pl.Mem.Right),
        )
        pl.store(y, [0, 0], out)
    return out


# ---------------------------------------------------------------------------
# Goldens
# ---------------------------------------------------------------------------


def _fixpipe_dequant(acc_i32: torch.Tensor, scale: float, *, relu: bool) -> torch.Tensor:
    """The fix-pipe's own order: activate the accumulator, scale, then clamp.

    The ReLU is a *pre*-quant stage -- pto-isa spells it ``ReluPreMode`` -- so it
    sees the raw INT32 accumulator and the multiply happens afterwards. Written
    in this order on purpose: ``relu(x * scale)`` is the same function for every
    ``scale > 0``, so only ``acc_to_gm_negative_scale`` tells them apart, and it
    is what measured this.
    """
    activated = torch.clamp(acc_i32.float(), min=0.0) if relu else acc_i32.float()
    return torch.clamp(activated * scale, -FP16_MAX, FP16_MAX).to(torch.float16)


def _int_score(k: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """``k @ q.T`` in INT32 -- exact, so it contributes no tolerance."""
    return k.int() @ q.int().t()


def _draw_gm_kq(seed: int, low: int, high: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    k = torch.randint(low, high, (M, K), dtype=torch.int8, generator=gen)
    q = torch.randint(low, high, (N, K), dtype=torch.int8, generator=gen)
    return k, q


def _gm_case(kernel, name, scale, *, relu, low=-4, high=5, seed=0, **kwargs):
    """Acc->GM: the dequantized score lands straight in an FP16 tensor."""
    return st.case(
        kernel,
        inputs={
            "k": st.zeros((M, K), torch.int8),
            "q": st.zeros((N, K), torch.int8),
            ("k", "q"): lambda s=seed, lo=low, hi=high: _draw_gm_kq(s, lo, hi),
            "out": st.zeros((M, N), torch.float16),
        },
        name=name,
        golden=lambda tensors, sc=scale, rl=relu: _fixpipe_dequant(
            _int_score(tensors["k"], tensors["q"]), sc, relu=rl
        ),
        **kwargs,
    )


def _draw_relu_abe() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    a = torch.randn(M, K, dtype=torch.bfloat16, generator=gen)
    b = torch.randn(K, N, dtype=torch.bfloat16, generator=gen)
    e = torch.randn(N, H, dtype=torch.bfloat16, generator=gen)
    return a, b, e


def _relu_only_case(kernel, name, **kwargs):
    """``relu(a @ b) @ e`` with a BF16 on-chip intermediate."""

    # BF16 throughout: the scratch the ReLU writes is BF16 (the unscaled
    # writeback's only narrowing target here), and tile.matmul requires both
    # operands to share a dtype, so `e` must match it.
    def golden(tensors):
        activated = torch.clamp(tensors["a"].float() @ tensors["b"].float(), min=0.0)
        return activated.to(torch.bfloat16).float() @ tensors["e"].float()

    return st.case(
        kernel,
        inputs={
            "a": st.zeros((M, K), torch.bfloat16),
            "b": st.zeros((K, N), torch.bfloat16),
            "e": st.zeros((N, H), torch.bfloat16),
            ("a", "b", "e"): _draw_relu_abe,
            "out": st.zeros((M, H), torch.float32),
        },
        name=name,
        golden=golden,
        **kwargs,
    )


def _draw_scaled_mat_kqw() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    k = torch.randint(-4, 5, (M, K), dtype=torch.int8, generator=gen)
    q = torch.randint(-4, 5, (N, K), dtype=torch.int8, generator=gen)
    w = torch.randn(N, H, dtype=torch.float16, generator=gen)
    return k, q, w


def _scaled_mat_case(kernel, name, **kwargs):
    """``dequant_relu(k @ q.T) @ w`` with an FP16 on-chip intermediate."""

    def golden(tensors):
        score = _fixpipe_dequant(_int_score(tensors["k"], tensors["q"]), SCALE, relu=True)
        return score.float() @ tensors["w"].float()

    return st.case(
        kernel,
        inputs={
            "k": st.zeros((M, K), torch.int8),
            "q": st.zeros((N, K), torch.int8),
            "w": st.zeros((N, H), torch.float16),
            ("k", "q", "w"): _draw_scaled_mat_kqw,
            "out": st.zeros((M, H), torch.float32),
        },
        name=name,
        golden=golden,
        **kwargs,
    )


# A direct FP16 store rounds once and stops, so it is tight.
_STORE_TOL = {"rtol": 1e-3, "atol": 1e-3}


@pytest.mark.platforms("a2a3", "a2a3sim")
@st.cases(
    _gm_case(score_dequant_relu_to_gm, "acc_to_gm_dequant_relu", SCALE, relu=True, **_STORE_TOL),
    # A scale with a full mantissa, and no ReLU, so the multiply is on its own.
    _gm_case(
        score_inexact_scale_no_relu_to_gm,
        "acc_to_gm_inexact_scale",
        SCALE_INEXACT,
        relu=False,
        **_STORE_TOL,
    ),
    # The order discriminator. `relu(x)*s` and `relu(x*s)` differ at every
    # element for s < 0, so passing this is direct evidence for the documented
    # order rather than agreement by construction.
    _gm_case(
        score_negative_scale_to_gm,
        "acc_to_gm_negative_scale",
        SCALE_NEGATIVE,
        relu=True,
        **_STORE_TOL,
    ),
    # Wide inputs * 4096 leave the FP16 range, so this asserts the DEQF16 clamp
    # rather than the infinity a plain cast would give.
    _gm_case(
        score_dequant_saturates_to_gm,
        "acc_to_gm_saturates",
        4096.0,
        relu=True,
        low=-100,
        high=101,
        **_STORE_TOL,
    ),
)
def test_acc_to_gm_epilogue(case_run):
    """``pto.tstore`` with a scale and ReLU, straight into an FP16 tensor."""
    case_run.assert_passed()


@pytest.mark.platforms("a2a3", "a2a3sim")
@st.cases(_relu_only_case(matmul_relu_to_mat, "acc_to_mat_relu_only", rtol=2e-2, atol=2e-2))
def test_acc_to_mat_relu_without_scale(case_run):
    """``pre_relu`` alone rides the unscaled FP32 -> BF16 narrowing."""
    case_run.assert_passed()


@pytest.mark.platforms(
    "a2a3",
    "a5",
    reason="Scaled INT32 Acc-to-FP16 Mat writebacks run on both architectures.",
)
@st.cases(
    _scaled_mat_case(
        _scaled_mat_program(False),
        "acc_to_mat_dequant_relu_then_matmul",
        rtol=2e-2,
        atol=2e-2,
    ),
    _scaled_mat_case(_scaled_mat_program(True), "scalar_tmov_dequant_relu", rtol=2e-2, atol=2e-2),
)
def test_acc_to_mat_scaled_relu(case_run):
    """Both offset insertion and whole-tile move scale the accumulator before the next matmul."""
    case_run.assert_passed()


@pl.jit
def vector_scale_writebacks(
    lhs: pl.Tensor[[32, 64], pl.INT8],
    rhs: pl.Tensor[[64, 32], pl.INT8],
    channel_words: pl.Tensor[[1, 32], pl.INT64],
    identity: pl.Tensor[[32, 32], pl.FP16],
    parent: pl.Tensor[[64, 32], pl.FP16],
    gm_out: pl.Out[pl.Tensor[[32, 32], pl.FP16]],
    mat_out: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
    inserted: pl.Out[pl.Tensor[[64, 32], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        lhs_mat = pl.tile.load(lhs, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        rhs_mat = pl.tile.load(rhs, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(pl.tile.move(lhs_mat, pl.Mem.Left), pl.tile.move(rhs_mat, pl.Mem.Right))
        fp_mat = pl.tile.load(channel_words, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
        scale = pl.tile.move(fp_mat, pl.Mem.Scaling)
        pl.tile.store(acc, [0, 0], gm_out, pre_quant=scale, cache=pl.CachePolicy.NORMAL_PERSISTENT)
        local = pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=scale)
        eye = pl.tile.load(identity, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        copied = pl.tile.matmul(pl.tile.move(local, pl.Mem.Left), pl.tile.move(eye, pl.Mem.Right))
        pl.tile.store(copied, [0, 0], mat_out)
        # The insert updates only the first 16 columns of the second panel.
        # Check both untouched regions, including the invalid Acc-column tail.
        panel = pl.tile.load(parent, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        narrowed = pl.tile.load(rhs, [0, 0], [64, 32], valid_shape=[64, 16], target_memory=pl.Mem.Mat)
        partial = pl.tile.matmul(pl.tile.move(lhs_mat, pl.Mem.Left), pl.tile.move(narrowed, pl.Mem.Right))
        panel = pl.tile.assemble(panel, partial, [32, 0], pre_quant=scale, pre_relu=True)
        readback = pl.tile.matmul(pl.tile.move(panel, pl.Mem.Left), pl.tile.move(eye, pl.Mem.Right))
        pl.tile.store(readback, [0, 0], inserted)
    return gm_out, mat_out, inserted


@pl.jit
def vector_scale_gm(lhs: pl.Tensor, rhs: pl.Tensor, words: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(lhs, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(rhs, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
        packed = pl.tile.load(words, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
        pl.tile.store(acc, [0, 0], out, pre_quant=pl.tile.move(packed, pl.Mem.Scaling))
    return out


@pl.jit
def vector_scale_extract(
    lhs: pl.Tensor[[32, 64], pl.INT8],
    rhs: pl.Tensor[[64, 32], pl.INT8],
    channel_words: pl.Tensor[[1, 32], pl.INT64],
    identity: pl.Tensor[[16, 16], pl.FP16],
    out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(lhs, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(rhs, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
        fp = pl.tile.move(
            pl.tile.load(channel_words, [0, 0], [1, 32], target_memory=pl.Mem.Mat), pl.Mem.Scaling
        )
        source = pl.tile.slice(acc, [16, 16], [16, 16])
        window = pl.tile.extract(
            source,
            0,
            0,
            [16, 16],
            target_memory=pl.Mem.Mat,
            dtype=pl.FP16,
            pre_quant=fp,
        )
        eye = pl.tile.load(identity, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        result = pl.matmul(pl.tile.move(window, pl.Mem.Left), pl.tile.move(eye, pl.Mem.Right))
        pl.tile.store(result, [0, 0], out)
    return out


def _make_vector_scale_inputs() -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    lhs = torch.randint(-4, 5, (32, 64), dtype=torch.int8, generator=gen)
    rhs = torch.randint(-4, 5, (64, 32), dtype=torch.int8, generator=gen)
    factors = ((torch.arange(32, dtype=torch.float32) % 7 + 1) / 16).reshape(1, 32)
    words = factors.view(torch.int32).to(torch.int64)
    return {
        "lhs": lhs,
        "rhs": rhs,
        "channel_words": words,
        "identity": torch.eye(32, dtype=torch.float16),
        "parent": torch.full((64, 32), -7.0, dtype=torch.float16),
        "gm_out": torch.zeros(32, 32, dtype=torch.float16),
        "mat_out": torch.zeros(32, 32, dtype=torch.float32),
        "inserted": torch.zeros(64, 32, dtype=torch.float32),
    }


def _vector_scale_golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    factors = ((torch.arange(32, dtype=torch.float32) % 7 + 1) / 16).reshape(1, 32)
    expected = ((tensors["lhs"].int() @ tensors["rhs"].int()).float() * factors).half()
    inserted = tensors["parent"].clone()
    inserted[32:, :16] = expected.relu()[:, :16]
    return {"gm_out": expected, "mat_out": expected.float(), "inserted": inserted.float()}


def _vector_scale_case():
    return st.case(
        vector_scale_writebacks,
        inputs=_make_vector_scale_inputs,
        name="vector_scale_writebacks",
        golden=_vector_scale_golden,
        atol=0,
        rtol=0,
    )


def _make_vector_scale_gm_words(output: torch.dtype) -> torch.Tensor:
    factors = torch.arange(1, 33, dtype=torch.float32).reshape(1, 32) / 32
    factors[:, 1::2] *= -1
    words = factors.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    if output == torch.int8:
        words |= 1 << 46
    return words


def _vector_scale_gm_golden(output: torch.dtype) -> torch.Tensor:
    factors = torch.arange(1, 33, dtype=torch.float32).reshape(1, 32) / 32
    factors[:, 1::2] *= -1
    expected = (64 * factors).expand(32, -1)
    if output == torch.uint8:
        expected = expected.clamp_min(0)
    return expected.to(output)


def _vector_scale_gm_case(inputs, output):
    # Alternating signs and a distinct factor per column detect a missing or replicated control word.
    return st.case(
        vector_scale_gm,
        inputs={
            "lhs": st.ones((32, 64), inputs),
            "rhs": st.ones((64, 32), inputs),
            "words": st.tensor(
                (1, 32), torch.int64, init=lambda out_dt=output: _make_vector_scale_gm_words(out_dt)
            ),
            "out": st.zeros((32, 32), output),
        },
        golden=lambda _, out_dt=output: {"out": _vector_scale_gm_golden(out_dt)},
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5", "a5sim")
@st.cases(
    _vector_scale_gm_case(torch.int8, torch.float16),
    _vector_scale_gm_case(torch.int8, torch.int8),
    _vector_scale_gm_case(torch.int8, torch.uint8),
    _vector_scale_gm_case(torch.float16, torch.int8),
    _vector_scale_gm_case(torch.float16, torch.uint8),
)
def test_vector_scale_gm(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a5", "a5sim")
@st.cases(_vector_scale_case())
def test_vector_scale_fixpipe(case_run):
    """Each channel has a distinct DEQF16 multiplier through store, move, and assemble."""
    case_run.assert_passed()


@pl.jit
def assemble_scaled_window(
    a: pl.Tensor,
    ident: pl.Tensor,
    out: pl.Out[pl.Tensor],
    dst_dtype: pl.constexpr,
    read_dtype: pl.constexpr,
    unsigned: pl.constexpr,
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a_mat = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        b_mat = pl.tile.load(ident, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        ident_left = pl.tile.move(b_mat, pl.Mem.Left)
        ident_right = pl.tile.move(b_mat, pl.Mem.Right)
        acc = pl.tile.matmul(pl.tile.move(a_mat, pl.Mem.Left), ident_right)
        if unsigned:
            # Cube consumes signed bytes. Bind a second descriptor to the same
            # L1 storage to observe the exact UINT8 bits through the identity.
            dst: pl.Tile[[32, 32], pl.UINT8, pl.MemRef("bytes"), pl.Mem.Mat] = pl.tile.create(
                [32, 32], pl.UINT8, target_memory=pl.Mem.Mat
            )
            dst: pl.Tile[[32, 32], pl.UINT8, pl.MemRef("bytes"), pl.Mem.Mat] = pl.tile.assemble(
                dst, acc, [0, 0], pre_quant=2.0
            )
            converted: pl.Tile[[32, 32], pl.INT8, pl.MemRef("bytes"), pl.Mem.Mat] = pl.tile.create(
                [32, 32], pl.INT8, target_memory=pl.Mem.Mat
            )
        else:
            dst = pl.tile.create([32, 32], dst_dtype, target_memory=pl.Mem.Mat)
            converted = pl.tile.assemble(dst, acc, [0, 0], pre_quant=2.0)
        # Generate the readback identity at its native dtype on-chip. This
        # also covers HiFloat8, which has no PyTorch host tensor dtype.
        unit = pl.tile.matmul(ident_left, ident_right)
        rhs = pl.tile.create([32, 32], read_dtype, target_memory=pl.Mem.Mat)
        rhs = pl.tile.assemble(rhs, unit, [0, 0], pre_quant=1.0)
        observed = pl.tile.matmul(pl.tile.move(converted, pl.Mem.Left), pl.tile.move(rhs, pl.Mem.Right))
        pl.tile.store(observed, [0, 0], out)
    return out


def _scaled_window_case(src_dtype, dst_dtype, torch_dst):
    # The positive/negative values catch saturation for signed bytes. The
    # HiFloat8 inputs give exactly representable scaled values (+/-0.5, zero).
    samples = [-120, -2, 0, 2, 120] if dst_dtype != pl.HF8 else [-0.25, 0, 0.25]
    out_dtype = torch.int32 if dst_dtype in (pl.INT8, pl.UINT8) else torch.float32

    def golden(tensors):
        scaled = tensors["a"].float() * 2
        if dst_dtype == pl.HF8:
            return scaled
        if dst_dtype in (pl.INT8, pl.UINT8):
            limits = torch.iinfo(torch_dst)
            return scaled.round().clamp(limits.min, limits.max).to(torch_dst).view(torch.int8).int()
        return scaled.to(torch_dst).float()

    return st.case(
        assemble_scaled_window,
        inputs={
            "a": st.tensor(
                (32, 32),
                src_dtype,
                init=lambda vals=samples, sdt=src_dtype: (
                    torch.tensor(vals, dtype=sdt)[torch.arange(1024) % len(vals)].reshape(32, 32)
                ),
            ),
            "ident": st.tensor((32, 32), src_dtype, init=lambda sdt=src_dtype: torch.eye(32).to(sdt)),
            "out": st.empty((32, 32), out_dtype),
            "dst_dtype": dst_dtype,
            "read_dtype": pl.INT8 if dst_dtype == pl.UINT8 else dst_dtype,
            "unsigned": dst_dtype == pl.UINT8,
        },
        name=f"{src_dtype}_input_to_{dst_dtype}",
        golden=golden,
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5", "a5sim")
@st.cases(
    _scaled_window_case(torch.float16, pl.INT8, torch.int8),
    _scaled_window_case(torch.int8, pl.INT8, torch.int8),
    _scaled_window_case(torch.int8, pl.UINT8, torch.uint8),
)
def test_assemble_scaled_integer(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a5", "a5sim")
@st.cases(
    _scaled_window_case(torch.float16, pl.UINT8, torch.uint8),
    _scaled_window_case(torch.float16, pl.FP16, torch.float16),
    _scaled_window_case(torch.float16, pl.BF16, torch.bfloat16),
    _scaled_window_case(torch.int8, pl.BF16, torch.bfloat16),
)
def test_a5_assemble_scaled(case_run):
    case_run.assert_passed()


@pytest.mark.platforms(
    "a5", reason="The pinned CPU FIXPIPE table omits the scaled FP32-to-float8 conversions."
)
@st.cases(
    _scaled_window_case(torch.float16, pl.HF8, None),
    _scaled_window_case(torch.float16, pl.FP8E4M3FN, torch.float8_e4m3fn),
)
def test_a5_assemble_scaled_float8(case_run):
    case_run.assert_passed()


@pl.jit
def runtime_scaled_assemble(
    a: pl.Tensor[[32, 32], pl.INT8],
    eye: pl.Tensor[[32, 32], pl.INT8],
    control: pl.Tensor,
    out: pl.Out[pl.Tensor[[32, 32], pl.INT32]],
    unsigned_word: pl.constexpr,
):
    with pl.at(level=pl.Level.CORE_GROUP):
        scale = pl.tensor.read(control, [0])
        if unsigned_word:
            scale = pl.cast(scale, pl.UINT64)
        left = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        right = pl.tile.load(eye, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        identity = pl.tile.move(right, pl.Mem.Right)
        acc = pl.tile.matmul(pl.tile.move(left, pl.Mem.Left), identity)
        mat = pl.tile.create([32, 32], pl.INT8, target_memory=pl.Mem.Mat)
        mat = pl.assemble(mat, acc, [0, 0], pre_quant=scale)
        observed = pl.tile.matmul(pl.tile.move(mat, pl.Mem.Left), identity)
        pl.tile.store(observed, [0, 0], out)
    return out


def _runtime_assemble_case(dtype):
    ctrl_dtype = torch.float32 if dtype == torch.float32 else torch.int64
    return st.case(
        runtime_scaled_assemble,
        inputs={
            "a": st.tensor(
                (32, 32),
                torch.int8,
                init=lambda: torch.tensor([-90, -3, 0, 2, 100], dtype=torch.int8)[
                    torch.arange(1024) % 5
                ].reshape(32, 32),
            ),
            "eye": st.tensor((32, 32), torch.int8, init=lambda: torch.eye(32).to(torch.int8)),
            "control": st.tensor(
                (1,),
                ctrl_dtype,
                init=lambda dt=dtype: (
                    torch.tensor([2.0])
                    if dt == torch.float32
                    else (torch.tensor([2.0]).view(torch.int32).long() | (1 << 46))
                ),
            ),
            "out": st.zeros((32, 32), torch.int32),
            "unsigned_word": dtype == torch.uint64,
        },
        name=f"runtime_assemble_{dtype}",
        golden=lambda tensors: {"out": (tensors["a"].int() * 2).clamp(-128, 127)},
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5", "a5sim")
@st.cases(*(_runtime_assemble_case(dtype) for dtype in (torch.float32, torch.int64, torch.uint64)))
def test_runtime_scaled_assemble(case_run):
    case_run.assert_passed()


def _constant_assemble_case(control, dtype, multiplier):
    typed = dtype is not None

    @pl.jit
    def main(
        a: pl.Tensor[[32, 32], pl.INT8],
        eye: pl.Tensor[[32, 32], pl.INT8],
        out: pl.Out[pl.Tensor[[32, 32], pl.INT32]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            left = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            right = pl.tile.load(eye, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            identity = pl.tile.move(right, pl.Mem.Right)
            acc = pl.tile.matmul(pl.tile.move(left, pl.Mem.Left), identity)
            mat = pl.tile.create([32, 32], pl.INT8, target_memory=pl.Mem.Mat)
            if typed:
                mat = pl.assemble(mat, acc, [0, 0], pre_quant=pl.const(control, dtype))
            else:
                mat = pl.assemble(mat, acc, [0, 0], pre_quant=control)
            observed = pl.tile.matmul(pl.tile.move(mat, pl.Mem.Left), identity)
            pl.tile.store(observed, [0, 0], out)
        return out

    return st.case(
        main,
        inputs={
            "a": st.tensor(
                (32, 32),
                torch.int8,
                init=lambda: torch.tensor([-96, -16, 0, 8, 96], dtype=torch.int8)[
                    torch.arange(1024) % 5
                ].reshape(32, 32),
            ),
            "eye": st.tensor((32, 32), torch.int8, init=lambda: torch.eye(32).to(torch.int8)),
            "out": st.zeros((32, 32), torch.int32),
        },
        name=f"constant_assemble_{dtype}_{control}",
        golden=lambda tensors, mult=multiplier: {"out": (tensors["a"].float() * mult).clamp(-128, 127).int()},
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5", "a5sim")
@st.cases(
    _constant_assemble_case(2, None, 2),
    _constant_assemble_case(-2, None, -2),
    _constant_assemble_case((1 << 46) | 0x3E800000, pl.INT64, 0.25),
    _constant_assemble_case((1 << 46) | 0x3E800000, pl.UINT64, 0.25),
)
def test_constant_scaled_assemble(case_run):
    case_run.assert_passed()


@pl.jit
def _insert_before_tail_store(
    x: pl.Tensor[[32, 32], pl.INT8],
    eye: pl.Tensor[[32, 32], pl.INT8],
    raw: pl.InOut[pl.Tensor[[32, 32], pl.INT32]],
    out: pl.Out[pl.Tensor[[32, 32], pl.INT32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        identity = pl.tile.load(eye, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        left = pl.tile.move(a, pl.Mem.Left)
        right = pl.tile.move(identity, pl.Mem.Right)
        for _ in pl.range(2):
            acc = pl.tile.matmul(left, right)
            mat = pl.tile.create([32, 32], pl.INT8, target_memory=pl.Mem.Mat)
            mat = pl.tile.assemble(mat, acc, [0, 0], pre_quant=0.5)
            observed = pl.tile.matmul(pl.tile.move(mat, pl.Mem.Left), right)
            pl.tile.store(observed, [0, 0], out)
            tail = pl.tile.set_validshape(acc, 16, 32)
            pl.tile.store(tail, [0, 0], raw)
    return raw, out


def _insert_then_store_golden(inputs):
    raw = inputs["raw"].clone()
    raw[:16] = inputs["x"][:16].int()
    return {"out": inputs["x"].int() // 2, "raw": raw}


@pytest.mark.platforms("a2a3", "a2a3sim", "a5", "a5sim")
@st.cases(
    st.case(
        _insert_before_tail_store,
        inputs={
            "x": st.tensor(
                (32, 32),
                torch.int8,
                init=lambda: 2 * (torch.arange(1024).reshape(32, 32) % 63 - 31).to(torch.int8),
            ),
            "eye": st.tensor((32, 32), torch.int8, init=lambda: torch.eye(32).to(torch.int8)),
            "raw": st.full((32, 32), -999, torch.int32),
            "out": st.zeros((32, 32), torch.int32),
        },
        name="assemble_before_tail_store",
        golden=_insert_then_store_golden,
        atol=0,
        rtol=0,
    )
)
def test_scaled_assemble_before_tail_store(case_run):
    case_run.assert_passed()


@pl.jit
def _wide_mat_assemble(
    x: pl.Tensor[[16, 32], pl.INT8],
    right: pl.Tensor[[32, 32], pl.INT8],
    eye: pl.Tensor[[32, 32], pl.INT8],
    blank: pl.Tensor[[2080, 32], pl.INT8],
    out: pl.Out[pl.Tensor[[48, 32], pl.INT32]],
    raw: pl.Out[pl.Tensor[[16, 32], pl.INT32]],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
        b = pl.tile.load(right, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
        pl.tile.store(acc, [0, 0], raw)
        panel = pl.tile.load(blank, [0, 0], [2080, 32], target_memory=pl.Mem.Mat)
        mat: pl.Tile[
            [1, 66560],
            pl.INT8,
            pl.Mem.Mat,
            pl.TileView(blayout=pl.TileLayout.col_major, slayout=pl.TileLayout.row_major),
        ] = pl.tile.reshape(panel, [1, 66560])
        # The normal MMA initializes all 512 physical Acc elements before the
        # single-row view supplies the TINSERT source row pitch.
        source = pl.tile.reshape(acc, [1, 512])
        mat = pl.tile.assemble(mat, source, [0, 65504], pre_quant=0.125)
        # One C0 block per row gives the reshaped NZ descriptor the same byte order.
        # Rows 2047..2062 span the write. Read surrounding initialized blocks too.
        matrix = pl.tile.reshape(mat, [2080, 32])
        block = pl.tile.extract(matrix, 2032, 0, [48, 32], target_memory=pl.Mem.Left)
        eye_mat = pl.tile.load(eye, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        observed = pl.tile.matmul(block, pl.tile.move(eye_mat, pl.Mem.Right))
        pl.tile.store(observed, [0, 0], out)
    return out, raw


def _wide_insert_golden(inputs):
    raw = inputs["x"].int() @ inputs["right"].int()
    panel = inputs["blank"][2032:2080].int().clone()
    panel[15:31] = raw // 8
    return {"out": panel, "raw": raw}


@pytest.mark.platforms("a2a3", "a2a3sim", "a5", "a5sim")
@st.cases(
    st.case(
        _wide_mat_assemble,
        inputs={
            "x": st.full((16, 32), 16, torch.int8),
            "right": st.ones((32, 32), torch.int8),
            "eye": st.tensor((32, 32), torch.int8, init=lambda: torch.eye(32).to(torch.int8)),
            "blank": st.ones((2080, 32), torch.int8),
            "out": st.zeros((48, 32), torch.int32),
            "raw": st.zeros((16, 32), torch.int32),
        },
        name="last_uint16_nz_byte_block",
        golden=_wide_insert_golden,
        atol=0,
        rtol=0,
    ),
)
def test_assemble_last_uint16_nz_byte_block(case_run):
    case_run.assert_passed()


@pl.jit
def runtime_scale_to_gm(a: pl.Tensor, b: pl.Tensor, control: pl.Tensor, out: pl.Out[pl.Tensor]):
    with pl.at(level=pl.Level.CORE_GROUP):
        x = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        y = pl.tile.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(x, y)
        scale = pl.tensor.read(control, [0])
        pl.tile.store(acc, [0, 0], out, pre_quant=scale)
    return out


def _draw_runtime_store_ab(dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(47)
    a = torch.randint(-4, 5, (32, 64), dtype=torch.int8, generator=generator).to(dtype)
    b = torch.randint(-4, 5, (64, 32), dtype=torch.int8, generator=generator).to(dtype)
    return a, b


def _runtime_store_case(*, fp32: bool, packed: bool):
    dtype = torch.bfloat16 if fp32 else torch.int8
    ctrl_dtype = torch.int64 if packed else torch.float32
    out_dtype = torch.float32 if fp32 else torch.float16
    return st.case(
        runtime_scale_to_gm,
        inputs={
            "a": st.zeros((32, 64), dtype),
            "b": st.zeros((64, 32), dtype),
            ("a", "b"): lambda dt=dtype: _draw_runtime_store_ab(dt),
            "control": st.tensor(
                (1,),
                ctrl_dtype,
                init=lambda pk=packed: (
                    torch.tensor([-0.75], dtype=torch.float32).view(torch.int32).to(torch.int64) & 0xFFFFFFFF
                    if pk
                    else torch.tensor([-0.75], dtype=torch.float32)
                ),
            ),
            "out": st.zeros((32, 32), out_dtype),
        },
        golden=lambda tensors, odt=out_dtype: ((tensors["a"].float() @ tensors["b"].float()) * -0.75).to(odt),
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5", reason="FP32-to-FP32 pre-quantization uses the A5 GM mode")
@st.cases(_runtime_store_case(fp32=True, packed=False), _runtime_store_case(fp32=True, packed=True))
def test_runtime_fp32_store(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(_runtime_store_case(fp32=False, packed=False), _runtime_store_case(fp32=False, packed=True))
def test_runtime_int32_store(case_run):
    case_run.assert_passed()


def _batched_scaled_store_case(accumulate, packed):
    @pl.jit
    def batched_store(lhs: pl.Tensor, rhs: pl.Tensor, control: pl.Tensor, out: pl.InOut[pl.Tensor]):
        with pl.at(level=pl.Level.CORE_GROUP):
            scale = pl.tensor.read(control, [0])
            a = pl.tile.load(lhs, [0, 0, 0], [2, 16, 32], target_memory=pl.Mem.Mat)
            b = pl.tile.load(rhs, [0, 0, 0], [2, 32, 32], target_memory=pl.Mem.Mat)
            acc = pl.tile.batch_matmul(a, b)
            if accumulate:
                acc = pl.tile.batch_matmul_acc(acc, a, b)
            out = pl.tile.store(acc, [1, 0, 0], out, pre_quant=scale)
        return out

    def _draw_batched_ab() -> tuple[torch.Tensor, torch.Tensor]:
        rng = torch.Generator().manual_seed(17)
        a = torch.randint(-3, 4, (2, 16, 32), generator=rng).half()
        b = torch.randint(-3, 4, (2, 32, 32), generator=rng).half()
        return a, b

    def _golden(tensors):
        expected = torch.full((3, 16, 32), -17, dtype=torch.float16)
        expected[1:] = (
            torch.bmm(tensors["lhs"].float(), tensors["rhs"].float()) * (2 if accumulate else 1) * 0.25
        )
        return expected

    ctrl_dtype = torch.int64 if packed else torch.float32
    return st.case(
        batched_store,
        inputs={
            "lhs": st.zeros((2, 16, 32), torch.float16),
            "rhs": st.zeros((2, 32, 32), torch.float16),
            ("lhs", "rhs"): _draw_batched_ab,
            "control": st.tensor(
                (1,),
                ctrl_dtype,
                init=lambda pk=packed: (
                    torch.tensor([0.25]).view(torch.int32).long() if pk else torch.tensor([0.25])
                ),
            ),
            "out": st.full((3, 16, 32), -17, torch.float16),
        },
        name=f"batched_fixpipe_store_accumulate_{accumulate}_packed_{packed}",
        golden=_golden,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(*(_batched_scaled_store_case(acc, packed) for acc in (False, True) for packed in (False, True)))
def test_batched_scaled_store(case_run):
    case_run.assert_passed()


@pl.jit
def quantized_atomic_stores(
    a: pl.Tensor,
    b: pl.Tensor,
    scale: pl.Tensor,
    words: pl.Tensor,
    scalar_out: pl.InOut[pl.Tensor],
    channel_out: pl.InOut[pl.Tensor],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        x = pl.tile.load(a, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        y = pl.tile.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(x, y)
        q = pl.tensor.read(scale, [0])
        fp = pl.tile.move(pl.tile.load(words, [0, 0], [1, 32], target_memory=pl.Mem.Mat), pl.Mem.Scaling)
        pl.tile.store(acc, [0, 0], scalar_out, pre_quant=q, atomic=pl.AtomicType.Add)
        pl.tile.store(acc, [0, 0], channel_out, pre_quant=fp, atomic=pl.AtomicType.Add)
    return scalar_out, channel_out


def _make_atomic_store_tensors(src_dtype: torch.dtype, dst_dtype: torch.dtype):
    generator = torch.Generator().manual_seed(17)
    a = torch.randint(-4, 5, (32, 64), generator=generator, dtype=torch.int8).to(src_dtype)
    b = torch.randint(-4, 5, (64, 32), generator=generator, dtype=torch.int8).to(src_dtype)
    scalar = torch.tensor([0.25])
    channels = ((torch.arange(32) % 4 + 1).float() / 8).reshape(1, 32)
    if dst_dtype == torch.float32:
        scalar.fill_(torch.finfo(dst_dtype).max)
        channels[:, 1::2] = scalar
    words = channels.view(torch.int32).long()
    previous = torch.full((32, 32), 7, dtype=dst_dtype)
    if dst_dtype == torch.int8:
        words |= 1 << 46
        previous = torch.tensor([127, -128], dtype=dst_dtype).repeat(32, 16)
    return a, b, scalar, channels, words, previous


def _quantized_atomic_store_case(src_dtype, dst_dtype):
    def _golden(tensors):
        _, _, scalar, channels, _, previous = _make_atomic_store_tensors(src_dtype, dst_dtype)
        acc = tensors["a"].float() @ tensors["b"].float()

        def converted_sum(factor):
            factor = (factor.view(torch.int32) & -8192).view(torch.float32)
            value = acc * factor
            if dst_dtype == torch.int8:
                value = value.round().clamp(-128, 127)
            return previous + value.to(dst_dtype)

        return {"scalar_out": converted_sum(scalar), "channel_out": converted_sum(channels)}

    def _joint_atomic_inputs():
        a, b, scalar, _, words, previous = _make_atomic_store_tensors(src_dtype, dst_dtype)
        return a, b, scalar, words, previous.clone(), previous.clone()

    return st.case(
        quantized_atomic_stores,
        inputs={
            "a": st.zeros((32, 64), src_dtype),
            "b": st.zeros((64, 32), src_dtype),
            "scale": st.zeros((1,), torch.float32),
            "words": st.zeros((1, 32), torch.int64),
            "scalar_out": st.zeros((32, 32), dst_dtype),
            "channel_out": st.zeros((32, 32), dst_dtype),
            ("a", "b", "scale", "words", "scalar_out", "channel_out"): _joint_atomic_inputs,
        },
        golden=_golden,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(
    _quantized_atomic_store_case(torch.int8, torch.bfloat16),
    _quantized_atomic_store_case(torch.bfloat16, torch.bfloat16),
    _quantized_atomic_store_case(torch.int8, torch.int8),
    _quantized_atomic_store_case(torch.bfloat16, torch.float32),
)
def test_quantized_atomic_stores(case_run):
    case_run.assert_passed()


def _make_vector_extract_inputs() -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(0)
    lhs = torch.randint(-4, 5, (32, 64), dtype=torch.int8, generator=generator)
    rhs = torch.randint(-4, 5, (64, 32), dtype=torch.int8, generator=generator)
    factors = (torch.arange(32, dtype=torch.float32) + 1).reshape(1, 32) / 16
    return {
        "lhs": lhs,
        "rhs": rhs,
        "channel_words": factors.view(torch.int32).to(torch.int64),
        "identity": torch.eye(16, dtype=torch.float16),
        "out": torch.zeros(16, 16),
    }


def _vector_extract_golden(tensors: dict[str, torch.Tensor]) -> torch.Tensor:
    factors = (torch.arange(32, dtype=torch.float32) + 1).reshape(1, 32) / 16
    # The window begins in the second aligned block of scale words. Starting
    # the FPC register at column zero would give smaller values in every column.
    return ((tensors["lhs"].int() @ tensors["rhs"].int()).float()[16:, 16:] * factors[:, 16:]).half().float()


def _vector_extract_case():
    return st.case(
        vector_scale_extract,
        inputs=_make_vector_extract_inputs,
        golden=_vector_extract_golden,
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(_vector_extract_case())
def test_fixpipe_vector_extract(case_run):
    case_run.assert_passed()


@pl.jit
def extract_channel_words(
    lhs: pl.Tensor,
    rhs: pl.Tensor,
    controls: pl.Tensor,
    identity: pl.Tensor,
    out: pl.Out[pl.Tensor],
    dtype: pl.constexpr,
    read_dtype: pl.constexpr,
    alias_result: pl.constexpr,
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(lhs, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        b = pl.tile.load(rhs, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
        product = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
        words = pl.tile.load(controls, [0, 0], [1, 64], target_memory=pl.Mem.Mat)
        fp = pl.tile.move(words, pl.Mem.Scaling)
        # An identity MMA reads the Mat result back. UINT8 and INT16 bind
        # the same bytes to a supported signed-byte or FP16 matrix operand.
        if alias_result:
            _extracted: pl.Tile[[16, 32], dtype, pl.MemRef("extracted"), pl.Mem.Mat] = pl.tile.extract(
                product, 16, 16, [16, 32], target_memory=pl.Mem.Mat, dtype=dtype, pre_quant=fp
            )
            observed: pl.Tile[[16, 32], read_dtype, pl.MemRef("extracted"), pl.Mem.Mat] = pl.tile.create(
                [16, 32], read_dtype, target_memory=pl.Mem.Mat
            )
        else:
            observed = pl.tile.extract(
                product, 16, 16, [16, 32], target_memory=pl.Mem.Mat, dtype=dtype, pre_quant=fp
            )
        eye = pl.tile.load(identity, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        result = pl.tile.matmul(pl.tile.move(observed, pl.Mem.Left), pl.tile.move(eye, pl.Mem.Right))
        pl.tile.store(result, [0, 0], out)
    return out


def _make_extract_channel_words_data(source: torch.dtype, target: torch.dtype):
    generator = torch.Generator().manual_seed(220)
    column = torch.arange(64).reshape(1, 64)
    if target == torch.int16:
        # The resulting INT16 bit patterns are finite, normal half values.
        lhs = torch.full((32, 64), 16, dtype=source)
        rhs = (32 + column % 17).expand(64, 64).to(source).contiguous()
        shift = (column // 3) % 3
        words = shift << 32
        raw = torch.bitwise_right_shift(lhs.int() @ rhs.int(), shift + 1).to(torch.int16)
        identity = torch.eye(32, dtype=torch.float16)
        expected = raw.view(torch.float16).float()
    else:
        lhs = torch.randint(-5, 6, (32, 64), generator=generator).to(source)
        rhs = torch.randint(-5, 6, (64, 64), generator=generator).to(source)
        factor = (column % 7 + 1).float() / 16
        factor[:, ::3] *= -1
        offset = column % 13 + (128 if target == torch.uint8 else 0)
        words = factor.view(torch.int32).long() & 0xFFFFFFFF | (offset << 37)
        if target == torch.int8:
            words |= 1 << 46
        lo, hi = (-128, 127) if target == torch.int8 else (0, 255)
        # FIXPIPE rounds the scaled accumulator before adding the integer offset.
        scaled = (lhs.float() @ rhs.float()) * factor
        raw = (scaled.round() + offset).clamp(lo, hi).to(target)
        identity = torch.eye(32, dtype=torch.int8)
        expected = raw.view(torch.int8).int()
    return lhs, rhs, words, identity, expected[16:32, 16:48].contiguous()


def _extract_channel_words_case(source, target):
    if target == torch.int16:
        read_type = pl.FP16
        dst_type = pl.INT16
        ident_dtype = torch.float16
        out_dtype = torch.float32
    else:
        read_type = pl.INT8
        dst_type = pl.INT8 if target == torch.int8 else pl.UINT8
        ident_dtype = torch.int8
        out_dtype = torch.int32
    return st.case(
        extract_channel_words,
        inputs={
            "lhs": st.zeros((32, 64), source),
            "rhs": st.zeros((64, 64), source),
            "controls": st.zeros((1, 64), torch.int64),
            "identity": st.zeros((32, 32), ident_dtype),
            ("lhs", "rhs", "controls", "identity"): lambda s=source, t=target: (
                _make_extract_channel_words_data(s, t)[:4]
            ),
            "out": st.zeros((16, 32), out_dtype),
            "dtype": dst_type,
            "read_dtype": read_type,
            "alias_result": dst_type != read_type,
        },
        name=f"extract_channel_words_{source}_{target}",
        golden=lambda _, s=source, t=target: _make_extract_channel_words_data(s, t)[4],
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim")
@st.cases(
    _extract_channel_words_case(torch.float16, torch.int8),
    _extract_channel_words_case(torch.int8, torch.int8),
    _extract_channel_words_case(torch.int8, torch.uint8),
    _extract_channel_words_case(torch.int8, torch.int16),
)
def test_910_extract_channel_words(case_run):
    case_run.assert_passed()


def _draw_scaled_extract_kqw() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    k = torch.randint(-4, 5, (M, K), dtype=torch.int8, generator=gen)
    q = torch.randint(-4, 5, (N, K), dtype=torch.int8, generator=gen)
    w = torch.randn(N // 2, H, dtype=torch.float16, generator=gen)
    return k, q, w


def _scaled_extract_case(*, packed: bool):
    def golden(tensors):
        window = _int_score(tensors["k"], tensors["q"])[16 : 16 + M // 2, 32 : 32 + N // 2]
        return _fixpipe_dequant(window, SCALE, relu=True).float() @ tensors["w"].float()

    coeff_dtype = torch.int64 if packed else torch.float32
    return st.case(
        score_dequant_relu_extract_window,
        inputs={
            "k": st.zeros((M, K), torch.int8),
            "q": st.zeros((N, K), torch.int8),
            "w": st.zeros((N // 2, H), torch.float16),
            ("k", "q", "w"): _draw_scaled_extract_kqw,
            "coefficient": st.tensor(
                (1,),
                coeff_dtype,
                init=lambda pk=packed: (
                    torch.tensor([SCALE], dtype=torch.float32).view(torch.int32).to(torch.int64)
                    if pk
                    else torch.tensor([SCALE], dtype=torch.float32)
                ),
            ),
            "out": st.zeros((M // 2, H), torch.float32),
        },
        golden=golden,
        rtol=2e-2,
        atol=2e-2,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(_scaled_extract_case(packed=False), _scaled_extract_case(packed=True))
def test_scaled_extract_window(case_run):
    case_run.assert_passed()


@pl.jit
def phased_mat_writebacks(
    lhs: pl.Tensor,
    rhs: pl.Tensor,
    controls: pl.Tensor,
    identity: pl.Tensor,
    parent: pl.Tensor,
    moved: pl.Out[pl.Tensor],
    final: pl.Out[pl.Tensor],
    window: pl.Out[pl.Tensor],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(lhs, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        b = pl.tile.load(rhs, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        fmat = pl.tile.load(controls, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
        fp = pl.tile.move(fmat, pl.Mem.Scaling)
        acc = pl.tile.matmul(
            pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right), acc_phase=pl.AccPhase.Final
        )
        first = pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=fp, st_phase=pl.STPhase.Partial)
        last = pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant=-0.5, st_phase=pl.STPhase.Final)
        target = pl.tile.load(parent, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
        target = pl.tile.assemble(target, acc, [32, 0], pre_quant=fp, pre_relu=True)
        eye = pl.tile.move(pl.tile.load(identity, [0, 0], [32, 32], target_memory=pl.Mem.Mat), pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(pl.tile.move(first, pl.Mem.Left), eye), [0, 0], moved)
        pl.tile.store(pl.tile.matmul(pl.tile.move(last, pl.Mem.Left), eye), [0, 0], final)
        pl.tile.store(pl.tile.matmul(pl.tile.move(target, pl.Mem.Left), eye), [0, 0], window)
    return moved, final, window


def _phased_mat_golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    factor = ((torch.arange(32, dtype=torch.float32) % 7) + 1).reshape(1, 32) / 8
    reference = tensors["lhs"].float() * factor
    inserted = tensors["parent"].float().clone()
    inserted[32:] = reference.relu()
    return {"moved": reference, "final": tensors["lhs"].float() * -0.5, "window": inserted}


def _phased_mat_case():
    return st.case(
        phased_mat_writebacks,
        inputs={
            "lhs": st.tensor(
                (32, 32),
                torch.int8,
                init=lambda: ((torch.arange(32 * 32).reshape(32, 32) % 13) - 6).to(torch.int8),
            ),
            "rhs": st.tensor((32, 32), torch.int8, init=lambda: torch.eye(32, dtype=torch.int8)),
            "controls": st.tensor(
                (1, 32),
                torch.int64,
                init=lambda: (((torch.arange(32, dtype=torch.float32) % 7) + 1).reshape(1, 32) / 8)
                .view(torch.int32)
                .long(),
            ),
            "identity": st.tensor((32, 32), torch.float16, init=lambda: torch.eye(32, dtype=torch.float16)),
            "parent": st.full((64, 32), -7.0, torch.float16),
            "moved": st.zeros((32, 32), torch.float32),
            "final": st.zeros((32, 32), torch.float32),
            "window": st.zeros((64, 32), torch.float32),
        },
        name="phased_mat_writebacks",
        golden=_phased_mat_golden,
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim", "a5")
@st.cases(_phased_mat_case())
def test_phased_mat_writebacks(case_run):
    case_run.assert_passed()


@pl.jit
def mat_shift_words(
    lhs: pl.Tensor,
    rhs: pl.Tensor,
    controls: pl.Tensor,
    scalar: pl.Tensor,
    identity: pl.Tensor,
    moved: pl.Out[pl.Tensor],
    inserted: pl.Out[pl.Tensor],
):
    with pl.at(level=pl.Level.CORE_GROUP):
        a = pl.tile.load(lhs, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        b = pl.tile.load(rhs, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        acc = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
        words = pl.tile.move(
            pl.tile.load(controls, [0, 0], [1, 32], target_memory=pl.Mem.Mat), pl.Mem.Scaling
        )
        word = pl.tensor.read(scalar, [0])
        _channels: pl.Tile[[32, 32], pl.INT16, pl.MemRef("shifts"), pl.Mem.Mat] = pl.tile.move(
            acc,
            pl.Mem.Mat,
            dtype=pl.INT16,
            pre_quant=words,
        )
        channel_bits: pl.Tile[[32, 32], pl.FP16, pl.MemRef("shifts"), pl.Mem.Mat] = pl.tile.create(
            [32, 32],
            pl.FP16,
            target_memory=pl.Mem.Mat,
        )
        target: pl.Tile[[32, 32], pl.INT16, pl.MemRef("shifted"), pl.Mem.Mat] = pl.tile.create(
            [32, 32],
            pl.INT16,
            target_memory=pl.Mem.Mat,
        )
        _shifted = pl.tile.assemble(target, acc, [0, 0], pre_quant=word)
        scalar_bits: pl.Tile[[32, 32], pl.FP16, pl.MemRef("shifted"), pl.Mem.Mat] = pl.tile.create(
            [32, 32],
            pl.FP16,
            target_memory=pl.Mem.Mat,
        )
        eye = pl.tile.move(pl.tile.load(identity, [0, 0], [32, 32], target_memory=pl.Mem.Mat), pl.Mem.Right)
        pl.tile.store(pl.tile.matmul(pl.tile.move(channel_bits, pl.Mem.Left), eye), [0, 0], moved)
        pl.tile.store(pl.tile.matmul(pl.tile.move(scalar_bits, pl.Mem.Left), eye), [0, 0], inserted)
    return moved, inserted


def _mat_shift_golden(tensors: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    acc = tensors["lhs"].int() @ tensors["rhs"].int()
    shift = (torch.arange(32).reshape(1, 32) % 3).long()
    return {
        "moved": (acc >> (shift + 1)).to(torch.int16).view(torch.float16).float(),
        "inserted": (acc >> 2).to(torch.int16).view(torch.float16).float(),
    }


def _mat_shift_case():
    return st.case(
        mat_shift_words,
        inputs={
            "lhs": st.full((32, 32), 32, torch.int8),
            "rhs": st.tensor(
                (32, 32),
                torch.int8,
                init=lambda: (32 + torch.arange(32).reshape(1, 32) % 17)
                .expand(32, -1)
                .to(torch.int8)
                .contiguous(),
            ),
            "controls": st.tensor(
                (1, 32), torch.int64, init=lambda: ((torch.arange(32).reshape(1, 32) % 3).long()) << 32
            ),
            "scalar": st.tensor((1,), torch.int64, init=lambda: torch.tensor([1 << 32], dtype=torch.int64)),
            "identity": st.tensor((32, 32), torch.float16, init=lambda: torch.eye(32, dtype=torch.float16)),
            "moved": st.zeros((32, 32), torch.float32),
            "inserted": st.zeros((32, 32), torch.float32),
        },
        name="mat_shift_words",
        golden=_mat_shift_golden,
        atol=0,
        rtol=0,
    )


@pytest.mark.platforms("a2a3", "a2a3sim")
@st.cases(_mat_shift_case())
def test_mat_shift_words(case_run):
    case_run.assert_passed()


def _unboxed_mat_program(blayout):
    @pl.jit
    def writeback(
        lhs: pl.Tensor, rhs: pl.Tensor, words: pl.Tensor, identity: pl.Tensor, out: pl.Out[pl.Tensor]
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            a = pl.tile.load(lhs, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            b = pl.tile.load(rhs, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(pl.tile.move(a, pl.Mem.Left), pl.tile.move(b, pl.Mem.Right))
            fp = pl.tile.move(pl.tile.load(words, [0, 0], [1, 32], target_memory=pl.Mem.Mat), pl.Mem.Scaling)
            _flat: pl.Tile[
                [32, 32],
                pl.FP16,
                pl.MemRef("dest"),
                pl.Mem.Mat,
                pl.TileView(blayout=blayout, slayout=pl.TileLayout.none_box, fractal=512),
            ] = pl.tile.move(
                acc,
                pl.Mem.Mat,
                blayout=blayout,
                slayout=pl.TileLayout.none_box,
                dtype=pl.FP16,
                pre_quant=fp,
            )
            # Read the same bytes as NZ to distinguish the actual ND and DN physical order.
            boxed: pl.Tile[[32, 32], pl.FP16, pl.MemRef("dest"), pl.Mem.Mat] = pl.tile.create(
                [32, 32],
                pl.FP16,
                target_memory=pl.Mem.Mat,
            )
            eye = pl.tile.load(identity, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            pl.tile.store(
                pl.tile.matmul(pl.tile.move(boxed, pl.Mem.Left), pl.tile.move(eye, pl.Mem.Right)), [0, 0], out
            )
        return out

    return writeback


def _unboxed_mat_golden(tensors: dict[str, torch.Tensor], dn: bool) -> torch.Tensor:
    factor = (torch.arange(32) % 7 + 1).float().reshape(1, 32) / 8
    flat = (tensors["lhs"].float() * factor).half()
    if dn:
        flat = flat.T.contiguous()
    return flat.reshape(2, 32, 16).transpose(0, 1).reshape(32, 32).float()


def _unboxed_mat_case(dn):
    layout = pl.TileLayout.col_major if dn else pl.TileLayout.row_major
    return st.case(
        _unboxed_mat_program(layout),
        inputs={
            "lhs": st.tensor(
                (32, 32),
                torch.int8,
                init=lambda: (torch.arange(32 * 32).reshape(32, 32) % 29 - 14).to(torch.int8),
            ),
            "rhs": st.tensor((32, 32), torch.int8, init=lambda: torch.eye(32, dtype=torch.int8)),
            "words": st.tensor(
                (1, 32),
                torch.int64,
                init=lambda: ((torch.arange(32) % 7 + 1).float().reshape(1, 32) / 8).view(torch.int32).long(),
            ),
            "identity": st.tensor((32, 32), torch.float16, init=lambda: torch.eye(32, dtype=torch.float16)),
            "out": st.zeros((32, 32), torch.float32),
        },
        name=f"unboxed_mat_{'dn' if dn else 'nd'}",
        golden=lambda tensors, is_dn=dn: _unboxed_mat_golden(tensors, is_dn),
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(_unboxed_mat_case(False), _unboxed_mat_case(True))
def test_unboxed_mat_writebacks(case_run):
    case_run.assert_passed()


def _conv_store_case(layout, gm, offsets, window):
    @pl.jit
    def conv_store(
        a: pl.Tensor[[32, 32], pl.INT8],
        b: pl.Tensor[[32, 32], pl.INT8],
        out: pl.InOut[pl.Tensor[gm, pl.FP16, layout]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            lhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            rhs = pl.tile.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(lhs, rhs)
            out = pl.tile.store(acc, offsets, out, shapes=window, pre_quant=0.5)
        return out

    def _make_conv_inputs():
        gen = torch.Generator().manual_seed(49)
        a = torch.randint(-4, 5, (32, 32), dtype=torch.int8, generator=gen)
        b = torch.randint(-4, 5, (32, 32), dtype=torch.int8, generator=gen)
        return {"a": a, "b": b, "out": torch.full(gm, 101, dtype=torch.float16)}

    def _conv_golden(tensors):
        expected = tensors["out"].clone()
        hwc = ((tensors["a"].float() @ tensors["b"].float()) * 0.5).reshape(2, 16, 32)
        if layout == pl.NHWC:
            panel = hwc
        elif layout == pl.NC1HWC0:
            panel = hwc.reshape(2, 16, 2, 16).permute(2, 0, 1, 3)
        else:
            panel = hwc.permute(2, 0, 1)
        region = tuple(slice(start, start + size) for start, size in zip(offsets, window, strict=True))
        expected[region] = panel.reshape(window)
        return expected

    return st.case(
        conv_store,
        inputs=_make_conv_inputs,
        name=f"conv_store_{layout.name}",
        golden=_conv_golden,
        rtol=0,
        atol=0,
    )


def _batched_conv_store_case(layout):
    blocked = layout == pl.NC1HWC0
    channels = 16 if blocked else 1
    shape = [2, 1, 1, 16, 16] if blocked else [2, 1, 1, 16]
    starts = [0] * len(shape)

    @pl.jit
    def store_batches(
        a: pl.Tensor[[32, 32], pl.INT8],
        b: pl.Tensor[[32, 32], pl.INT8],
        out: pl.Out[pl.Tensor[shape, pl.FP16, layout]],
    ):
        with pl.at(level=pl.Level.CORE_GROUP):
            lhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            rhs = pl.tile.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(lhs, rhs)
            valid = pl.tile.set_validshape(acc, 32, channels)
            out = pl.tile.store(valid, starts, out, pre_quant=0.5)
        return out

    def _make_batched_conv_inputs():
        gen = torch.Generator().manual_seed(11)
        a = torch.randint(-3, 4, (32, 32), dtype=torch.int8, generator=gen)
        b = torch.randint(-3, 4, (32, 32), dtype=torch.int8, generator=gen)
        return {"a": a, "b": b, "out": torch.empty(shape, dtype=torch.float16)}

    return st.case(
        store_batches,
        inputs=_make_batched_conv_inputs,
        golden=lambda tensors: ((tensors["a"].float() @ tensors["b"].float())[:, :channels] * 0.5)
        .half()
        .reshape(shape),
        name=f"batched_store_{layout.name}",
        rtol=0,
        atol=0,
    )


@st.cases(
    pytest.param(_batched_conv_store_case(pl.NCHW), marks=pytest.mark.platforms("a5")),
    pytest.param(_batched_conv_store_case(pl.NC1HWC0), marks=pytest.mark.platforms("a2a3", "a2a3sim")),
    pytest.param(
        _conv_store_case(pl.NHWC, [1, 2, 16, 64], [0, 0, 0, 16], [1, 2, 16, 32]),
        marks=pytest.mark.platforms("a5"),
    ),
    pytest.param(
        _conv_store_case(pl.NCHW, [1, 64, 2, 32], [0, 16, 0, 8], [1, 32, 2, 16]),
        marks=pytest.mark.platforms("a5"),
    ),
    pytest.param(
        _conv_store_case(pl.NCDHW, [1, 64, 2, 2, 32], [0, 16, 1, 0, 8], [1, 32, 1, 2, 16]),
        marks=pytest.mark.platforms("a5"),
    ),
    pytest.param(
        _conv_store_case(pl.NC1HWC0, [1, 4, 2, 16, 16], [0, 1, 0, 0, 0], [1, 2, 2, 16, 16]),
        marks=pytest.mark.platforms("a2a3", "a2a3sim"),
    ),
)
def test_quantized_conv_store(case_run):
    case_run.assert_passed()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
