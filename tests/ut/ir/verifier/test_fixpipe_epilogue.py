# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Tests for the FIXPIPE epilogue (``pre_quant`` / ``pre_relu``) dtype contract.

The cube's fix-pipe can multiply an accumulator by a scalar while it drains L0C,
which is what makes a *scale-bearing* conversion reachable without vector work:
``INT32 -> FP16`` (dequantization), ``INT32 -> INT8`` (requantization),
``FP32 -> INT8`` (quantization). Which pairs exist is per-backend and lives in
``Backend::CheckOpSupport``; ``FixpipeEpilogueValid`` enforces it
for the Acc->Mat writeback (``tile.assemble``) and ``AccToGmStoreValid`` for the
Acc->GM one (``tile.store``).

**Why these are errors and not perf hints.** There is no reliable backstop
underneath. ptoas verifies the quantized dtype pair on a2a3 only; on a5 it
accepts pairs pto-isa has no mode for, and pto-isa answers those from
``GetScalarPreQuantMode`` with ``QuantMode_t::NoQuant`` — which *drops the scale*
rather than failing. A pair these verifiers let through would compile, run, and
return unscaled numbers.

The A2/A3 table asserted below was measured against ptoas v0.61 by assembling
each pair; PTOAS 0.65 adds the typed ``TINSERT`` operands that make the
``INT32 -> FP16`` Mat form unambiguous on both A2/A3 and A5.
"""

import pypto
import pypto.language as pl
import pytest
from pypto import backend, passes
from pypto.backend import BackendType
from pypto.debug.torch_codegen import torch_codegen
from pypto.ir.pass_manager import OptimizationStrategy, PassManager

M, N, K, H = 128, 128, 64, 32
SCALE = 1.0 / 1024


@pytest.fixture(autouse=True)
def _reset_backend():
    yield
    backend.reset_for_testing()


def _run(prog, backend_type=BackendType.Ascend910):
    backend.reset_for_testing()
    backend.set_backend_type(backend_type)
    return PassManager.get_strategy(OptimizationStrategy.Default).run_passes(prog)


def _int_matmul_to_mat(mat_dtype, *, pre_quant: float | None = SCALE, pre_relu=False):
    """INT8 x INT8 -> INT32 Acc, drained into a ``mat_dtype`` Mat scratch that a
    second matmul then reads — the lightning-indexer shape from issue #2765."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            k: pl.Tensor[[M, K], pl.INT8],
            q: pl.Tensor[[N, K], pl.INT8],
            w: pl.Tensor[[N, H], mat_dtype],
            out: pl.Out[pl.Tensor[[M, H], pl.FP32]],
        ) -> pl.Tensor[[M, H], pl.FP32]:
            k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
            q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(
                pl.tile.move(k_mat, target_memory=pl.Mem.Left),
                pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
            )
            s_mat = pl.tile.create([M, N], mat_dtype, target_memory=pl.Mem.Mat)
            s_mat = pl.tile.assemble(s_mat, acc, [0, 0], pre_quant=pre_quant, pre_relu=pre_relu)
            w_mat = pl.tile.load(w, [0, 0], [N, H], target_memory=pl.Mem.Mat)
            y = pl.tile.matmul(
                pl.tile.move(s_mat, target_memory=pl.Mem.Left),
                pl.tile.move(w_mat, target_memory=pl.Mem.Right),
            )
            return pl.tile.store(y, [0, 0], out)

    return Prog


def _float_matmul_to_mat(mat_dtype, *, pre_quant: float | None = SCALE):
    """FP16 x FP16 -> FP32 Acc drained into a ``mat_dtype`` Mat scratch."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[M, K], pl.FP16],
            b: pl.Tensor[[K, N], pl.FP16],
            w: pl.Tensor[[N, H], mat_dtype],
            out: pl.Out[pl.Tensor[[M, H], pl.FP32]],
        ) -> pl.Tensor[[M, H], pl.FP32]:
            a_mat = pl.tile.load(a, [0, 0], [M, K], target_memory=pl.Mem.Mat)
            b_mat = pl.tile.load(b, [0, 0], [K, N], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(
                pl.tile.move(a_mat, target_memory=pl.Mem.Left),
                pl.tile.move(b_mat, target_memory=pl.Mem.Right),
            )
            s_mat = pl.tile.create([M, N], mat_dtype, target_memory=pl.Mem.Mat)
            s_mat = pl.tile.assemble(s_mat, acc, [0, 0], pre_quant=pre_quant)
            w_mat = pl.tile.load(w, [0, 0], [N, H], target_memory=pl.Mem.Mat)
            y = pl.tile.matmul(
                pl.tile.move(s_mat, target_memory=pl.Mem.Left),
                pl.tile.move(w_mat, target_memory=pl.Mem.Right),
            )
            return pl.tile.store(y, [0, 0], out)

    return Prog


def _int_matmul_to_gm(out_dtype, *, pre_quant: float | None = SCALE, pre_relu=False):
    """INT8 x INT8 -> INT32 Acc stored straight to an ``out_dtype`` tensor."""

    @pl.program
    class Prog:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            k: pl.Tensor[[M, K], pl.INT8],
            q: pl.Tensor[[N, K], pl.INT8],
            out: pl.Out[pl.Tensor[[M, N], out_dtype]],
        ) -> pl.Tensor[[M, N], out_dtype]:
            k_mat = pl.tile.load(k, [0, 0], [M, K], target_memory=pl.Mem.Mat)
            q_mat = pl.tile.load(q, [0, 0], [N, K], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(
                pl.tile.move(k_mat, target_memory=pl.Mem.Left),
                pl.tile.move(pl.tile.transpose_view(q_mat), target_memory=pl.Mem.Right),
            )
            return pl.tile.store(acc, [0, 0], out, pre_quant=pre_quant, pre_relu=pre_relu)

    return Prog


def _scaled_extract(src="FP32", dst="FP16", control="0.0"):
    return pl.parse_program(
        "@pl.program\n"
        "class Program:\n"
        "    @pl.function(type=pl.FunctionType.InCore)\n"
        f"    def kernel(self, acc: pl.Tile[[32, 32], pl.{src}, pl.Mem.Acc], "
        "factor: pl.Scalar[pl.FP32], word: pl.Scalar[pl.UINT64], "
        "channels: pl.Tile[[1, 32], pl.INT64, pl.Mem.Scaling]) "
        f"-> pl.Tile[[16, 32], pl.{dst}, pl.Mem.Mat]:\n"
        f"        return pl.tile.extract(acc, 0, 0, [16, 32], target_memory=pl.Mem.Mat, "
        f"dtype=pl.{dst}, pre_quant={control})\n"
    )


def _verify_fixpipe(prog, target):
    backend.set_backend_type(target)
    properties = passes.IRPropertySet()
    properties.insert(passes.IRProperty.FixpipeEpilogueValid)
    passes.verify_properties(properties, prog, "test")


@pytest.mark.parametrize(
    ("target", "src", "dst", "control", "message"),
    [
        (BackendType.Ascend910, "FP32", "FP16", "0.0", "does not support fp32 -> fp16"),
        (BackendType.Ascend910, "FP32", "FP16", "factor", "does not support fp32 -> fp16"),
        (BackendType.Ascend910, "FP32", "UINT8", "channels", "does not support fp32 -> uint8"),
        (BackendType.Ascend910, "INT32", "INT16", "factor", "does not support int32 -> int16"),
        (BackendType.Ascend950, "FP32", "FP32", "factor", "does not support fp32 -> fp32"),
    ],
)
def test_extract_rejects_unsupported_scale(target, src, dst, control, message):
    with pytest.raises(pypto.Error, match=message):
        _verify_fixpipe(_scaled_extract(src, dst, control), target)


@pytest.mark.parametrize(
    ("target", "src", "dst", "control"),
    [
        (BackendType.Ascend910, "INT32", "FP16", "factor"),
        (BackendType.Ascend950, "FP32", "FP16", "0.0"),
        (BackendType.Ascend950, "INT32", "FP16", "channels"),
        (BackendType.Ascend950, "FP32", "HF8", "channels"),
        (BackendType.Ascend950, "FP32", "HF8", "word"),
    ],
)
def test_extract_accepts_supported_scale(target, src, dst, control):
    _verify_fixpipe(_scaled_extract(src, dst, control), target)


@pytest.mark.parametrize(
    ("source", "target"),
    [("FP32", "INT8"), ("INT32", "INT8"), ("INT32", "UINT8"), ("INT32", "FP16"), ("INT32", "INT16")],
)
def test_910_extract_accepts_packed_channel_words(source, target):
    _verify_fixpipe(_scaled_extract(source, target, "channels"), BackendType.Ascend910)


@pytest.mark.parametrize(
    ("memory", "dst", "kwargs", "message"),
    [
        ("Vec", "FP16", '{"pre_relu": True}', "requires an Acc source"),
        ("Vec", "FP16", '{"pre_quant": 0.5}', "requires an Acc source"),
        ("Vec", "FP16", "{}", "requires an Acc source"),
        ("Acc", "FP32", '{"pre_relu": True}', "unscaled FIXPIPE conversion"),
        ("Acc", "INT8", "{}", "unscaled FIXPIPE conversion"),
    ],
)
def test_extract_rejects_invalid_resolved_writeback(memory, dst, kwargs, message):
    # Recorded IR already has a result type, as can happen after a transformation.
    program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, src: pl.Tile[[32, 32], pl.FP32, pl.Mem.{memory}]):
        pl._dump.call("tile.extract", [src, 0, 0, (16, 32)], pl.Tile[[16, 32], pl.{dst}, pl.Mem.Mat],
                      kwargs={kwargs})
""")
    with pytest.raises(pypto.Error, match=message):
        _verify_fixpipe(program, BackendType.Ascend950)


def test_extract_rejects_unsupported_scale_in_default_pipeline_and_torch():
    @pl.program
    class Program:
        @pl.function(type=pl.FunctionType.InCore)
        def kernel(
            self,
            a: pl.Tensor[[32, 32], pl.FP16],
            b: pl.Tensor[[32, 32], pl.FP16],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP16]],
        ) -> pl.Tensor[[16, 32], pl.FP16]:
            lhs = pl.tile.load(a, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            rhs = pl.tile.load(b, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
            acc = pl.tile.matmul(pl.tile.move(lhs, pl.Mem.Left), pl.tile.move(rhs, pl.Mem.Right))
            window = pl.tile.extract(
                acc, 0, 0, [16, 32], target_memory=pl.Mem.Mat, dtype=pl.FP16, pre_quant=0.5
            )
            return pl.tile.store(pl.tile.move(window, pl.Mem.Vec), [0, 0], out)

    with pytest.raises(pypto.Error, match="FixpipeEpilogueValid"):
        _run(Program)
    prog = _scaled_extract(control="factor")
    with pytest.raises(ValueError, match="does not support fp32 -> fp16"):
        torch_codegen(prog, backend_type=BackendType.Ascend910)
    torch_codegen(prog, backend_type=BackendType.Ascend950)


class TestAccToMatPreQuant:
    """``tile.assemble`` — the Acc->Mat (``pto.tinsert``) writeback."""

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_int32_to_fp16_scale_is_supported(self, backend_type):
        """PTOAS 0.65 emits the typed scaled ``TINSERT`` on both backends."""
        _run(_int_matmul_to_mat(pl.FP16, pre_relu=True), backend_type)

    @pytest.mark.parametrize("mat_dtype", [pl.FP16, pl.BF16])
    def test_a5_supports_scaled_fp32_narrowing(self, mat_dtype):
        _run(_float_matmul_to_mat(mat_dtype), BackendType.Ascend950)

    def test_a5_supports_scaled_int32_to_bf16(self):
        _run(_int_matmul_to_mat(pl.BF16), BackendType.Ascend950)

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    def test_int16_target_requires_a_shift_count(self, backend_type):
        @pl.program
        class Program:
            @pl.function(type=pl.FunctionType.InCore)
            def assemble(
                self,
                target: pl.Tile[[32, 32], pl.INT16, pl.Mem.Mat],
                acc: pl.Tile[[32, 32], pl.INT32, pl.Mem.Acc],
            ):
                return pl.tile.assemble(target, acc, [0, 0], pre_quant=SCALE)

        with pytest.raises(pypto.Error, match="FixpipeEpilogueValid") as excinfo:
            _verify_fixpipe(Program, backend_type)
        assert "cannot be assembled" in str(excinfo.value)

    @pytest.mark.parametrize("control", ["0.5", "scale", "word"])
    def test_910_rejects_scaled_fp32_to_fp16_move_during_verification(self, control):
        program = pl.parse_program(f"""
@pl.program
class Program:
    @pl.function(type=pl.FunctionType.InCore)
    def kernel(self, x: pl.Tensor[[32, 32], pl.FP16], scale: pl.Scalar[pl.FP32],
               word: pl.Scalar[pl.UINT64], out: pl.Out[pl.Tensor[[32, 32], pl.FP32]]):
        panel = pl.tile.load(x, [0, 0], [32, 32], target_memory=pl.Mem.Mat)
        rhs = pl.tile.move(panel, pl.Mem.Right)
        acc = pl.tile.matmul(pl.tile.move(panel, pl.Mem.Left), rhs)
        converted = pl.tile.move(acc, pl.Mem.Mat, dtype=pl.FP16, pre_quant={control})
        result = pl.tile.matmul(pl.tile.move(converted, pl.Mem.Left), rhs)
        return pl.tile.store(result, [0, 0], out)
""")
        _run(program, BackendType.Ascend950)
        with pytest.raises(pypto.Error, match="FixpipeEpilogueValid") as caught:
            _run(program, BackendType.Ascend910)
        assert "Supported Mat targets from a 'fp32' accumulator here are int8" in str(caught.value)

    @pytest.mark.parametrize("mat_dtype", [pl.FP16, pl.BF16])
    def test_910_rejects_unsupported_fp32_targets(self, mat_dtype):
        with pytest.raises(pypto.Error, match="FixpipeEpilogueValid") as excinfo:
            _run(_float_matmul_to_mat(mat_dtype))
        assert "Supported Mat targets from a 'fp32' accumulator here are int8" in str(excinfo.value)

    @pytest.mark.parametrize("backend_type", [BackendType.Ascend910, BackendType.Ascend950])
    @pytest.mark.parametrize("acc_dtype", [pl.INT32, pl.FP32])
    def test_uint8_mat_target(self, backend_type, acc_dtype):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                target: pl.Tile[[32, 32], pl.UINT8, pl.Mem.Mat],
                acc: pl.Tile[[32, 32], acc_dtype, pl.Mem.Acc],
            ):
                return pl.tile.assemble(target, acc, [0, 0], pre_quant=2.0)

        backend.set_backend_type(backend_type)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.FixpipeEpilogueValid)
        diagnostics = passes.PropertyVerifierRegistry.verify(props, Prog)
        if backend_type == BackendType.Ascend910 and acc_dtype == pl.FP32:
            assert len(diagnostics) == 1
            assert "cannot be assembled" in diagnostics[0].message
        else:
            assert diagnostics == []

    def test_910_accepts_a_channel_scale_on_assemble(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                target: pl.Tile[[32, 32], pl.FP16, pl.Mem.Mat],
                acc: pl.Tile[[32, 32], pl.INT32, pl.Mem.Acc],
                scale: pl.Tile[[1, 32], pl.UINT64, pl.Mem.Scaling],
            ):
                return pl.tile.assemble(target, acc, [0, 0], pre_quant=scale)

        backend.set_backend_type(BackendType.Ascend910)
        props = passes.IRPropertySet()
        props.insert(passes.IRProperty.FixpipeEpilogueValid)
        diagnostics = passes.PropertyVerifierRegistry.verify(props, Prog)
        assert diagnostics == []

    def test_910_rejects_int32_to_bf16(self):
        with pytest.raises(pypto.Error, match="FixpipeEpilogueValid"):
            _run(_int_matmul_to_mat(pl.BF16))

    def test_pre_relu_alone_needs_a_converting_writeback(self):
        """Acc -> Mat has two lowerings and only one is the fix-pipe.

        A same-dtype assemble is an MTE1 ``pto.subview`` + ``pto.tmov`` with no
        fix-pipe in the path, so it can carry no activation — unlike the
        Acc -> GM store, where every write is a fix-pipe drain and ``pre_relu``
        alone is fine. Until the emitter and this verifier shared one predicate
        (``CubeMatWritebackUsesFixpipe``) they disagreed here, and this program
        passed verification only to trip the emitter's own internal check.
        """

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[M, K], pl.FP16],
                b: pl.Tensor[[K, N], pl.FP16],
                out: pl.Out[pl.Tensor[[M, N], pl.FP32]],
            ) -> pl.Tensor[[M, N], pl.FP32]:
                a_mat = pl.tile.load(a, [0, 0], [M, K], target_memory=pl.Mem.Mat)
                b_mat = pl.tile.load(b, [0, 0], [K, N], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(
                    pl.tile.move(a_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(b_mat, target_memory=pl.Mem.Right),
                )
                # Same dtype as the accumulator: no conversion, so no fix-pipe.
                s_mat = pl.tile.create([M, N], pl.FP32, target_memory=pl.Mem.Mat)
                s_mat = pl.tile.assemble(s_mat, acc, [0, 0], pre_relu=True)
                vec = pl.tile.move(s_mat, target_memory=pl.Mem.Vec)
                return pl.tile.store(vec, [0, 0], out)

        with pytest.raises(pypto.Error, match="FixpipeEpilogueValid") as excinfo:
            _run(Prog)
        message = str(excinfo.value)
        assert "no unscaled FIXPIPE writeback from fp32 to fp32 on a2a3" in message, message

    def test_epilogue_on_a_non_acc_to_mat_move_is_rejected(self):
        """The epilogue is part of the cube writeback; a Vec-to-Vec assemble has
        no fix-pipe to configure, so asking for one is a mistake rather than a
        no-op that quietly drops the scale."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[32, 16], pl.FP32]],
            ) -> pl.Tensor[[32, 16], pl.FP32]:
                src = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
                dst = pl.tile.create([32, 16], pl.FP32, target_memory=pl.Mem.Vec)
                dst = pl.tile.assemble(dst, src, [0, 0], pre_relu=True)
                return pl.tile.store(dst, [0, 0], out)

        with pytest.raises(pypto.Error, match="FixpipeEpilogueValid") as excinfo:
            _run(Prog)
        assert "has no meaning on any other move" in str(excinfo.value)


class TestAccToGmPreQuant:
    """``tile.store`` — the Acc->GM (``pto.tstore``) writeback."""

    def test_int32_to_fp16_dequant_with_relu_is_accepted(self):
        _run(_int_matmul_to_gm(pl.FP16, pre_relu=True))

    def test_int32_to_int8_requant_is_accepted_though_int8_is_not_a_plain_destination(self):
        """INT8 is *not* in ``SupportsAccToGmDtype`` — a plain Acc->GM store
        cannot reach it. A requantizing one can, which is why the pre_quant path
        replaces that whitelist check instead of being layered on top of it."""
        _run(_int_matmul_to_gm(pl.INT8))

    def test_fp32_accumulator_to_fp16_is_rejected_on_a2a3(self):
        """The A2/A3 quantized tstore reaches only i8/ui8 from an FP32
        accumulator, so this asks for a mode that does not exist."""

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[M, K], pl.FP16],
                b: pl.Tensor[[K, N], pl.FP16],
                out: pl.Out[pl.Tensor[[M, N], pl.FP16]],
            ) -> pl.Tensor[[M, N], pl.FP16]:
                a_mat = pl.tile.load(a, [0, 0], [M, K], target_memory=pl.Mem.Mat)
                b_mat = pl.tile.load(b, [0, 0], [K, N], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(
                    pl.tile.move(a_mat, target_memory=pl.Mem.Left),
                    pl.tile.move(b_mat, target_memory=pl.Mem.Right),
                )
                return pl.tile.store(acc, [0, 0], out, pre_quant=SCALE)

        with pytest.raises(pypto.Error, match="AccToGmStoreValid") as excinfo:
            _run(Prog)
        message = str(excinfo.value)
        assert "no scale-bearing fp32 -> fp16 mode" in message, message
        assert "Supported destinations from a 'fp32' accumulator here are int8/uint8" in message, message

    def test_a2a3_rejects_a5_only_per_column_fp32_to_fp16(self):
        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                a: pl.Tensor[[M, K], pl.FP16],
                b: pl.Tensor[[K, N], pl.FP16],
                words: pl.Tensor[[1, N], pl.UINT64],
                out: pl.Out[pl.Tensor[[M, N], pl.FP16]],
            ):
                left = pl.tile.load(a, [0, 0], [M, K], target_memory=pl.Mem.Mat)
                right = pl.tile.load(b, [0, 0], [K, N], target_memory=pl.Mem.Mat)
                acc = pl.tile.matmul(pl.tile.move(left, pl.Mem.Left), pl.tile.move(right, pl.Mem.Right))
                packed = pl.tile.load(words, [0, 0], [1, N], target_memory=pl.Mem.Mat)
                return pl.tile.store(acc, [0, 0], out, pre_quant=pl.tile.move(packed, pl.Mem.Scaling))

        with pytest.raises(pypto.Error, match="AccToGmStoreValid"):
            _run(Prog, BackendType.Ascend910)
        _run(Prog, BackendType.Ascend950)

    @pytest.mark.parametrize("kwarg", ["pre_quant", "pre_relu"])
    def test_epilogue_on_a_vec_source_store_is_rejected(self, kwarg):
        """A store from the vector unit is an MTE3 DMA with no fix-pipe in the
        path. ptoas does reject ``reluPreMode`` there, but only against a
        generated ``.pto`` line — and a ``pre_quant`` on a Vec source it accepts
        and then ignores, which is the silent case this guard exists for."""
        scale = SCALE if kwarg == "pre_quant" else None
        relu = kwarg == "pre_relu"

        @pl.program
        class Prog:
            @pl.function(type=pl.FunctionType.InCore)
            def kernel(
                self,
                x: pl.Tensor[[16, 16], pl.FP32],
                out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
            ) -> pl.Tensor[[16, 16], pl.FP32]:
                t = pl.tile.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
                return pl.tile.store(t, [0, 0], out, pre_quant=scale, pre_relu=relu)

        with pytest.raises(pypto.Error, match="AccToGmStoreValid") as excinfo:
            _run(Prog)
        assert "source tile is Vec-resident, not Acc" in str(excinfo.value)

    def test_plain_store_still_rejects_an_unscaled_scaled_conversion(self):
        """Regression guard: adding the pre_quant branch must not weaken the
        existing unscaled rule. Without a scale, ``i32 -> f16`` is still the
        dequantization the fix-pipe cannot do."""
        with pytest.raises(pypto.Error, match="AccToGmStoreValid") as excinfo:
            _run(_int_matmul_to_gm(pl.FP16, pre_quant=None))
        assert "needs a scale this store cannot carry" in str(excinfo.value)


@pytest.mark.parametrize("op", ["move", "assemble"])
@pytest.mark.parametrize(
    ("arch", "source", "target", "operand", "accepted"),
    [
        (BackendType.Ascend910, "INT32", "INT16", "word", True),
        (BackendType.Ascend910, "INT32", "INT16", "columns", True),
        (BackendType.Ascend910, "INT32", "INT16", "factor", False),
        (BackendType.Ascend910, "INT32", "INT16", "2", False),
        (BackendType.Ascend910, "FP32", "UINT8", "columns", False),
        (BackendType.Ascend910, "INT32", "BF16", "columns", False),
        (BackendType.Ascend950, "INT32", "INT16", "word", False),
        (BackendType.Ascend950, "INT32", "INT16", "columns", False),
    ],
)
def test_mat_raw_control_modes(op, arch, source, target, operand, accepted):
    arguments = f"acc, pl.Mem.Mat, dtype=pl.{target}" if op == "move" else "dest, acc, [0, 0]"
    program = pl.parse_program(
        "@pl.program\n"
        "class Prog:\n"
        "    @pl.function(type=pl.FunctionType.InCore)\n"
        f"    def kernel(self, acc: pl.Tile[[32, 32], pl.{source}, pl.Mem.Acc], "
        f"dest: pl.Tile[[32, 32], pl.{target}, pl.Mem.Mat], factor: pl.Scalar[pl.FP32], "
        "word: pl.Scalar[pl.INT64], columns: pl.Tile[[1, 32], pl.INT64, pl.Mem.Scaling]):\n"
        f"        return pl.tile.{op}({arguments}, pre_quant={operand})"
    )
    if accepted:
        _verify_fixpipe(program, arch)
    else:
        with pytest.raises(pypto.Error, match="no scale-bearing"):
            _verify_fixpipe(program, arch)


@pytest.mark.parametrize("layout", ["row_major", "col_major"])
def test_unboxed_mat_writeback_is_target_specific(layout):
    program = pl.parse_program(
        "@pl.program\n"
        "class Prog:\n"
        "    @pl.function(type=pl.FunctionType.InCore)\n"
        "    def kernel(self, acc: pl.Tile[[32, 32], pl.INT32, pl.Mem.Acc]):\n"
        f"        return pl.tile.move(acc, pl.Mem.Mat, blayout=pl.TileLayout.{layout}, "
        "slayout=pl.TileLayout.none_box, dtype=pl.FP16, pre_quant=0.5)"
    )
    _verify_fixpipe(program, BackendType.Ascend950)
    backend.reset_for_testing()
    with pytest.raises(pypto.Error, match="unboxed Acc-to-Mat"):
        _verify_fixpipe(program, BackendType.Ascend910)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
