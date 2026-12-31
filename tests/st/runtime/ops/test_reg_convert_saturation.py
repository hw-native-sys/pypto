# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""A5 regression tests for pl.reg.convert saturation under inherited SPR.CTRL state.

On Ascend A5 (dav-c310), hardware cold start and CANN ``asc_init()`` leave
``SPR.CTRL[60] = 1`` (``USE_GLOBAL``), causing the hardware to ignore the
per-instruction ``#sat`` operand of ``VCVTFF`` / ``VCVTFI`` and substitute
global ``CTRL[48]`` (float) / ``CTRL[59]`` (cast) bits instead.

These tests poison ``CTRL[60]``, ``CTRL[48]``, and ``CTRL[59]`` immediately
before ``kernel_entry``'s A5 vector reset and verify that both ``saturate=True``
and ``saturate=False`` follow the instruction-level flag across all supported
narrowing conversions. The tile-cast test starts with CTRL[60] cleared to
emulate a preceding register conversion and verify restoration of USE_GLOBAL.
"""

from dataclasses import replace

import pypto.language as pl
import pytest
import torch
from harness import st
from pypto import CacheConfig
from pypto.backend import BackendType, pto_backend
from pypto.runtime import ExecutionMode

LANES = 64

# Poison patterns emulated before kernel_entry's CTRL[60] reset:
# - non_sat_global: CTRL[60]=1 (USE_GLOBAL), CTRL[48]=1 (FLOAT non-sat), CTRL[59]=1 (CAST non-sat).
#   Without the entry reset, saturate=True is silently overridden to non-saturating.
# - sat_global: CTRL[60]=1 (USE_GLOBAL), CTRL[48]=0 (FLOAT sat), CTRL[59]=0 (CAST sat).
#   Without the entry reset, saturate=False is silently overridden to saturating.
_POISON_PATTERNS = [
    pytest.param(1, 1, id="poison_non_sat_global"),
    pytest.param(0, 0, id="poison_sat_global"),
]


def _poison_before_ctrl_write(
    monkeypatch: pytest.MonkeyPatch, write: str, poison: str, *, expect_vf_guard: bool = False
) -> None:
    """Inject the inherited state inside the same A5 device guard as the entry write."""
    generate_wrapper = pto_backend._generate_kernel_wrapper

    def poison_inherited_ctrl(func, ptoas_code, **kwargs):
        source = generate_wrapper(func, ptoas_code, **kwargs)
        body, signature, entry = source.partition("void kernel_entry(__gm__ int64_t* args)")
        if expect_vf_guard:
            assert "struct __PyptoRegSatCtrlGuard" in body
        assert signature and entry.count(write) == 1
        return body + signature + entry.replace(write, poison + write, 1)

    monkeypatch.setattr(pto_backend, "_generate_kernel_wrapper", poison_inherited_ctrl)


def _install_ctrl_poison(monkeypatch: pytest.MonkeyPatch, ctrl48: int, ctrl59: int) -> None:
    op48 = "sbitset1" if ctrl48 else "sbitset0"
    op59 = "sbitset1" if ctrl59 else "sbitset0"
    _poison_before_ctrl_write(
        monkeypatch,
        "    set_ctrl(sbitset0(get_ctrl(), 60));\n",
        "    set_ctrl(sbitset1(get_ctrl(), 60));\n"
        f"    set_ctrl({op48}(get_ctrl(), 48));\n"
        f"    set_ctrl({op59}(get_ctrl(), 59));\n",
    )


def _repeat_to_lanes(values: list[float]) -> torch.Tensor:
    repeats = (LANES + len(values) - 1) // len(values)
    return torch.tensor((values * repeats)[:LANES], dtype=torch.float32).reshape(1, LANES)


def _fresh_config(test_config):
    return replace(
        test_config,
        arch=BackendType.Ascend950,
        execution_mode=ExecutionMode.ONBOARD,
        cache_config=CacheConfig(enabled=False),
    )


@pytest.mark.platforms("a5")
@pytest.mark.parametrize("ctrl48,ctrl59", _POISON_PATTERNS)
@pytest.mark.parametrize("saturate", [True, False], ids=["sat", "nosat"])
def test_reg_convert_fp32_to_fp8_clears_inherited_ctrl(test_config, monkeypatch, ctrl48, ctrl59, saturate):
    """FP32 -> FP8E4M3FN obeys per-instruction saturate despite poisoned CTRL[60]."""
    _install_ctrl_poison(monkeypatch, ctrl48, ctrl59)

    @pl.jit.incore
    def convert_kernel(
        src: pl.Tensor[[1, LANES], pl.FP32],
        out: pl.Out[pl.Tensor[[1, LANES], pl.UINT8]],
    ) -> pl.Tensor[[1, LANES], pl.UINT8]:
        x_tile = pl.reshape(pl.load(src, [0, 0], [1, LANES], target_memory=pl.Mem.Vec), [LANES])
        y_tile = pl.tile.create([LANES], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            x = pl.reg.load(x_tile, lanes=LANES)
            fp8 = pl.reg.convert(x, dtype=pl.FP8E4M3FN, rounding="R", saturate=saturate)
            raw = pl.reg.interpret_cast(fp8, dtype=pl.UINT8)
            y_tile = pl.reg.store(y_tile, value=raw)
        pl.store(pl.reshape(y_tile, [1, LANES]), [0, 0], out)
        return out

    @pl.jit
    def entry(
        src: pl.Tensor[[1, LANES], pl.FP32],
        out: pl.Out[pl.Tensor[[1, LANES], pl.UINT8]],
    ) -> pl.Tensor[[1, LANES], pl.UINT8]:
        return convert_kernel(src, out)

    # -490.0 / +490.0 / +1000.0 exceed FP8 E4M3FN max finite magnitude (448.0).
    # In E4M3FN: -448.0 = 0xFE, +448.0 = 0x7E, -1.5 = 0xBC, 0.0 = 0x00, 1.5 = 0x3C;
    # NaN has exponent=0xF and mantissa=0x7 (0x7F or 0xFF).
    values = [-490.0, 490.0, -448.0, 448.0, -1.5, 0.0, 1.5, 1000.0]
    src = _repeat_to_lanes(values)
    out = torch.zeros((1, LANES), dtype=torch.uint8)
    config = _fresh_config(test_config)

    if config.codegen_only:
        entry.compile(config=config)
        return

    compiled = entry.compile(src, out, config=config)
    compiled(src, out, config=config)

    got = out.reshape(-1)
    if saturate:
        expected_cycle = [0xFE, 0x7E, 0xFE, 0x7E, 0xBC, 0x00, 0x3C, 0x7E]
        expected = torch.tensor((expected_cycle * (LANES // len(expected_cycle)))[:LANES], dtype=torch.uint8)
        torch.testing.assert_close(got, expected, rtol=0, atol=0)
    else:
        for idx in range(LANES):
            slot = idx % len(values)
            byte = int(got[idx].item())
            if slot in (0, 1, 7):
                assert (byte & 0x7F) == 0x7F, (
                    f"lane {idx} ({values[slot]}): expected FP8 NaN, got 0x{byte:02x}"
                )
            else:
                expected_in_range = {2: 0xFE, 3: 0x7E, 4: 0xBC, 5: 0x00, 6: 0x3C}[slot]
                assert byte == expected_in_range, (
                    f"lane {idx} ({values[slot]}): expected 0x{expected_in_range:02x}, got 0x{byte:02x}"
                )


@pytest.mark.platforms("a5")
@pytest.mark.parametrize("ctrl48,ctrl59", _POISON_PATTERNS)
@pytest.mark.parametrize("saturate", [True, False], ids=["sat", "nosat"])
def test_reg_convert_fp32_to_fp16_clears_inherited_ctrl(test_config, monkeypatch, ctrl48, ctrl59, saturate):
    """FP32 -> FP16 obeys per-instruction saturate despite poisoned CTRL[60]."""
    _install_ctrl_poison(monkeypatch, ctrl48, ctrl59)

    @pl.jit.incore
    def convert_kernel(
        src: pl.Tensor[[1, LANES], pl.FP32],
        out: pl.Out[pl.Tensor[[1, LANES], pl.FP16]],
    ) -> pl.Tensor[[1, LANES], pl.FP16]:
        x_tile = pl.reshape(pl.load(src, [0, 0], [1, LANES], target_memory=pl.Mem.Vec), [LANES])
        y_tile = pl.tile.create([LANES], dtype=pl.FP16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            x = pl.reg.load(x_tile, lanes=LANES)
            y = pl.reg.convert(x, dtype=pl.FP16, rounding="R", saturate=saturate)
            y_tile = pl.reg.store(y_tile, value=y)
        pl.store(pl.reshape(y_tile, [1, LANES]), [0, 0], out)
        return out

    @pl.jit
    def entry(
        src: pl.Tensor[[1, LANES], pl.FP32],
        out: pl.Out[pl.Tensor[[1, LANES], pl.FP16]],
    ) -> pl.Tensor[[1, LANES], pl.FP16]:
        return convert_kernel(src, out)

    values = [-70000.0, 70000.0, -65504.0, 65504.0, -1.5, 0.0, 1.5, 1.0e10]
    src = _repeat_to_lanes(values)
    out = torch.zeros((1, LANES), dtype=torch.float16)
    config = _fresh_config(test_config)

    if config.codegen_only:
        entry.compile(config=config)
        return

    compiled = entry.compile(src, out, config=config)
    compiled(src, out, config=config)

    if saturate:
        expected = torch.clamp(src, -65504.0, 65504.0).to(torch.float16)
    else:
        expected = src.to(torch.float16)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.platforms("a5")
@pytest.mark.parametrize("ctrl48,ctrl59", _POISON_PATTERNS)
@pytest.mark.parametrize("saturate", [True, False], ids=["sat", "nosat"])
def test_reg_convert_fp32_to_bf16_clears_inherited_ctrl(test_config, monkeypatch, ctrl48, ctrl59, saturate):
    """FP32 -> BF16 obeys per-instruction saturate despite poisoned CTRL[60]."""
    _install_ctrl_poison(monkeypatch, ctrl48, ctrl59)

    @pl.jit.incore
    def convert_kernel(
        src: pl.Tensor[[1, LANES], pl.FP32],
        out: pl.Out[pl.Tensor[[1, LANES], pl.BF16]],
    ) -> pl.Tensor[[1, LANES], pl.BF16]:
        x_tile = pl.reshape(pl.load(src, [0, 0], [1, LANES], target_memory=pl.Mem.Vec), [LANES])
        y_tile = pl.tile.create([LANES], dtype=pl.BF16, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            x = pl.reg.load(x_tile, lanes=LANES)
            y = pl.reg.convert(x, dtype=pl.BF16, rounding="R", saturate=saturate)
            y_tile = pl.reg.store(y_tile, value=y)
        pl.store(pl.reshape(y_tile, [1, LANES]), [0, 0], out)
        return out

    @pl.jit
    def entry(
        src: pl.Tensor[[1, LANES], pl.FP32],
        out: pl.Out[pl.Tensor[[1, LANES], pl.BF16]],
    ) -> pl.Tensor[[1, LANES], pl.BF16]:
        return convert_kernel(src, out)

    # BF16 max finite magnitude is 3.3895313892515355e38 (0x7F7F); +/-3.4e38 is finite FP32
    # that overflows BF16.
    bf16_max = float(torch.finfo(torch.bfloat16).max)
    values = [-3.4e38, 3.4e38, -bf16_max, bf16_max, -1.5, 0.0, 1.5, 3.4028234e38]
    src = _repeat_to_lanes(values)
    out = torch.zeros((1, LANES), dtype=torch.bfloat16)
    config = _fresh_config(test_config)

    if config.codegen_only:
        entry.compile(config=config)
        return

    compiled = entry.compile(src, out, config=config)
    compiled(src, out, config=config)

    if saturate:
        expected = torch.clamp(src, -bf16_max, bf16_max).to(torch.bfloat16)
    else:
        expected = src.to(torch.bfloat16)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.platforms("a5")
@pytest.mark.parametrize("ctrl48,ctrl59", _POISON_PATTERNS)
@pytest.mark.parametrize("saturate", [True, False], ids=["sat", "nosat"])
def test_reg_convert_fp32_to_int32_clears_inherited_ctrl(test_config, monkeypatch, ctrl48, ctrl59, saturate):
    """FP32 -> INT32 obeys per-instruction saturate despite poisoned CTRL[60]."""
    _install_ctrl_poison(monkeypatch, ctrl48, ctrl59)

    @pl.jit.incore
    def convert_kernel(
        src: pl.Tensor[[1, LANES], pl.FP32],
        out: pl.Out[pl.Tensor[[1, LANES], pl.INT32]],
    ) -> pl.Tensor[[1, LANES], pl.INT32]:
        x_tile = pl.reshape(pl.load(src, [0, 0], [1, LANES], target_memory=pl.Mem.Vec), [LANES])
        y_tile = pl.tile.create([LANES], dtype=pl.INT32, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            x = pl.reg.load(x_tile, lanes=LANES)
            y = pl.reg.convert(x, dtype=pl.INT32, rounding="Z", saturate=saturate)
            y_tile = pl.reg.store(y_tile, value=y)
        pl.store(pl.reshape(y_tile, [1, LANES]), [0, 0], out)
        return out

    @pl.jit
    def entry(
        src: pl.Tensor[[1, LANES], pl.FP32],
        out: pl.Out[pl.Tensor[[1, LANES], pl.INT32]],
    ) -> pl.Tensor[[1, LANES], pl.INT32]:
        return convert_kernel(src, out)

    values = [-3.0e9, 3.0e9, -2147483648.0, 1000.0, -1000.0, 0.0, 42.75, -42.75]
    src = _repeat_to_lanes(values)
    out = torch.zeros((1, LANES), dtype=torch.int32)
    config = _fresh_config(test_config)

    if config.codegen_only:
        entry.compile(config=config)
        return

    compiled = entry.compile(src, out, config=config)
    compiled(src, out, config=config)

    if saturate:
        expected_cycle = [-2147483648, 2147483647, -2147483648, 1000, -1000, 0, 42, -42]
    else:
        # With #sat=0 the two overflow slots wrap modulo 2**32.
        expected_cycle = [1294967296, -1294967296, -2147483648, 1000, -1000, 0, 42, -42]
    expected = torch.tensor(expected_cycle, dtype=torch.int32).repeat(LANES // len(expected_cycle))
    torch.testing.assert_close(out.reshape(-1), expected, rtol=0, atol=0)


def _masked_convert_case(
    dtype, torch_dtype, rounding, *, source=pl.FP32, torch_source=torch.float32, sat=True
):
    lanes = 128
    active = 65

    @pl.jit.incore
    def convert_kernel(
        src: pl.Tensor[[1, lanes], source],
        out: pl.Out[pl.Tensor[[1, lanes], dtype]],
    ) -> pl.Tensor[[1, lanes], dtype]:
        x_tile = pl.reshape(pl.load(src, [0, 0], [1, lanes], target_memory=pl.Mem.Vec), [lanes])
        y_tile = pl.tile.create([lanes], dtype=dtype, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            x = pl.reg.load(x_tile, lanes=lanes)
            keep = pl.reg.active_mask(active, lanes=lanes)
            y = pl.reg.convert(x, dtype=dtype, rounding=rounding, saturate=sat, mask=keep)
            y_tile = pl.reg.store(y_tile, value=y)
        pl.store(pl.reshape(y_tile, [1, lanes]), [0, 0], out)
        return out

    @pl.jit
    def entry(
        src: pl.Tensor[[1, lanes], source],
        out: pl.Out[pl.Tensor[[1, lanes], dtype]],
    ) -> pl.Tensor[[1, lanes], dtype]:
        return convert_kernel(src, out)

    def golden(tensors):
        src = tensors["src"]
        if not sat:
            expected = src.to(torch_dtype).clone()
        elif torch_dtype.is_floating_point:
            limit = torch.finfo(torch_dtype).max
            expected = src.clamp(-limit, limit).to(torch_dtype)
        else:
            limits = torch.iinfo(torch_dtype)
            expected = src.double().clamp(limits.min, limits.max).to(torch_dtype)
        # Lane 64 starts a second FP32 register. The full store exposes the
        # conversion result for every lane, including those cleared by its mask.
        expected[:, active:] = 0
        return expected

    def _make_src() -> torch.Tensor:
        if torch_source.is_floating_point:
            large = torch.finfo(torch_source).max if dtype == pl.BF16 or source == pl.FP16 else 3e9
            raw_vals = [-large, large, -42.75, 42.75, 1.125, -1.125, 3.5, 0.5]
        else:
            raw_vals = [-32769, 32768, -129, 128, -42, 42, -1, 1]
        vals = torch.tensor(raw_vals, dtype=torch_source)
        return vals.repeat(lanes // vals.numel()).reshape(1, lanes)

    name = f"masked_convert_{dtype}" if source == pl.FP32 else f"masked_convert_{source}_to_{dtype}"
    return st.case(
        entry,
        inputs={
            "src": st.tensor((1, lanes), torch_source, init=_make_src),
            "out": st.full((1, lanes), -1, torch_dtype),
        },
        name=name,
        golden=golden,
        rtol=0,
        atol=0,
    )


@pytest.mark.platforms("a5")
@st.cases(
    _masked_convert_case(pl.FP16, torch.float16, "R"),
    _masked_convert_case(pl.BF16, torch.bfloat16, "R"),
    _masked_convert_case(pl.FP8E4M3FN, torch.float8_e4m3fn, "R"),
    _masked_convert_case(pl.FP8E5M2, torch.float8_e5m2, "R"),
    _masked_convert_case(pl.INT16, torch.int16, "Z"),
    _masked_convert_case(pl.INT32, torch.int32, "Z"),
    _masked_convert_case(pl.FP32, torch.float32, None, source=pl.FP16, torch_source=torch.float16, sat=None),
    _masked_convert_case(pl.INT16, torch.int16, None, source=pl.INT32, torch_source=torch.int32),
)
def test_reg_convert_source_mask_zeros_inactive_lanes(case_run):
    case_run.assert_passed()


@pytest.mark.platforms("a5")
@pytest.mark.parametrize("saturation_mode", ["on", "off"])
def test_bf16_to_fp16_tile_cast_restores_ctrl60_after_reg_convert(test_config, monkeypatch, saturation_mode):
    _poison_before_ctrl_write(
        monkeypatch,
        "    set_ctrl(sbitset1(get_ctrl(), 60));\n",
        "    set_ctrl(sbitset0(get_ctrl(), 60));\n",
    )

    @pl.jit.incore
    def cast_kernel(
        src: pl.Tensor[[1, LANES], pl.BF16],
        out: pl.Out[pl.Tensor[[1, LANES], pl.FP16]],
    ) -> pl.Tensor[[1, LANES], pl.FP16]:
        tile = pl.load(src, [0, 0], [1, LANES], target_memory=pl.Mem.Vec)
        converted = pl.cast(tile, pl.FP16, saturation_mode=saturation_mode)
        pl.store(converted, [0, 0], out)
        return out

    @pl.jit
    def entry(
        src: pl.Tensor[[1, LANES], pl.BF16],
        out: pl.Out[pl.Tensor[[1, LANES], pl.FP16]],
    ) -> pl.Tensor[[1, LANES], pl.FP16]:
        return cast_kernel(src, out)

    config = _fresh_config(test_config)
    if config.codegen_only:
        entry.compile(config=config)
        return

    values = [-70000.0, 70000.0, -65504.0, 65504.0, -1.5, 0.0, 1.5, 1.0e10]
    src = _repeat_to_lanes(values).to(torch.bfloat16)
    out = torch.zeros((1, LANES), dtype=torch.float16)
    compiled = entry.compile(src, out, config=config)
    compiled(src, out, config=config)

    if saturation_mode == "on":
        expected = torch.clamp(src.float(), -65504.0, 65504.0).to(torch.float16)
    else:
        expected = src.to(torch.float16)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.platforms("a5")
@pytest.mark.parametrize("reg_saturate", [True, False], ids=["sat", "nosat"])
@pytest.mark.parametrize("cast_saturation_mode", ["on", "off"])
def test_mixed_reg_convert_and_bf16_to_fp16_tile_cast_in_same_kernel(
    test_config, monkeypatch, reg_saturate, cast_saturation_mode
):
    _poison_before_ctrl_write(
        monkeypatch,
        "    set_ctrl(sbitset1(get_ctrl(), 60));\n",
        "    set_ctrl(sbitset0(get_ctrl(), 60));\n",
        expect_vf_guard=True,
    )

    @pl.jit.incore
    def mixed_kernel(
        bf16: pl.Tensor[[2, LANES], pl.BF16],
        fp32: pl.Tensor[[1, LANES], pl.FP32],
        out_fp16_before: pl.Out[pl.Tensor[[1, LANES], pl.FP16]],
        out_fp8: pl.Out[pl.Tensor[[1, LANES], pl.UINT8]],
        out_fp16_after: pl.Out[pl.Tensor[[1, LANES], pl.FP16]],
    ):
        # Separate rows keep the two casts distinct through common subexpression elimination.
        first = pl.load(bf16, [0, 0], [1, LANES], target_memory=pl.Mem.Vec)
        before = pl.cast(first, pl.FP16, saturation_mode=cast_saturation_mode)
        pl.store(before, [0, 0], out_fp16_before)

        src = pl.reshape(pl.load(fp32, [0, 0], [1, LANES], target_memory=pl.Mem.Vec), [LANES])
        dst = pl.tile.create([LANES], dtype=pl.UINT8, target_memory=pl.Mem.Vec)
        with pl.reg_scope():
            x = pl.reg.load(src, lanes=LANES)
            y = pl.reg.convert(x, dtype=pl.FP8E4M3FN, rounding="R", saturate=reg_saturate)
            raw = pl.reg.interpret_cast(y, dtype=pl.UINT8)
            dst = pl.reg.store(dst, value=raw)
        pl.store(pl.reshape(dst, [1, LANES]), [0, 0], out_fp8)

        second = pl.load(bf16, [1, 0], [1, LANES], target_memory=pl.Mem.Vec)
        after = pl.cast(second, pl.FP16, saturation_mode=cast_saturation_mode)
        pl.store(after, [0, 0], out_fp16_after)
        return out_fp16_before, out_fp8, out_fp16_after

    @pl.jit
    def entry(
        bf16: pl.Tensor[[2, LANES], pl.BF16],
        fp32: pl.Tensor[[1, LANES], pl.FP32],
        out_fp16_before: pl.Out[pl.Tensor[[1, LANES], pl.FP16]],
        out_fp8: pl.Out[pl.Tensor[[1, LANES], pl.UINT8]],
        out_fp16_after: pl.Out[pl.Tensor[[1, LANES], pl.FP16]],
    ):
        return mixed_kernel(bf16, fp32, out_fp16_before, out_fp8, out_fp16_after)

    config = _fresh_config(test_config)
    if config.codegen_only:
        entry.compile(config=config)
        return

    row = _repeat_to_lanes([-70000.0, 70000.0, -1.5, 1.5]).to(torch.bfloat16)
    bf16 = torch.cat((row, -row))
    fp32 = _repeat_to_lanes([-490.0, 490.0, -1.5, 1.5])
    before = torch.zeros((1, LANES), dtype=torch.float16)
    after = torch.zeros_like(before)
    fp8 = torch.zeros((1, LANES), dtype=torch.uint8)
    compiled = entry.compile(bf16, fp32, before, fp8, after, config=config)
    compiled(bf16, fp32, before, fp8, after, config=config)

    expected = bf16.float()
    if cast_saturation_mode == "on":
        expected = expected.clamp(-65504.0, 65504.0)
    expected = expected.to(torch.float16)
    torch.testing.assert_close(before, expected[:1], rtol=0, atol=0)
    torch.testing.assert_close(after, expected[1:], rtol=0, atol=0)

    cycles = fp8.reshape(-1, 4)
    expected_bytes = [0xFE, 0x7E, 0xBC, 0x3C]
    if not reg_saturate:
        # E4M3FN permits either NaN sign (0x7F or 0xFF) in the two overflow lanes.
        cycles = cycles.clone()
        cycles[:, :2] &= 0x7F
        expected_bytes[:2] = [0x7F, 0x7F]
    expected_fp8 = torch.tensor(expected_bytes, dtype=torch.uint8).expand_as(cycles)
    torch.testing.assert_close(cycles, expected_fp8, rtol=0, atol=0)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
