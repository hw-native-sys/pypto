# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Host-side coverage for the rank-local native prefill handoff."""

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch

from examples.models.deepseek_v4_flash.dspark_cache import native_cache_rows
from examples.models.deepseek_v4_flash.dspark_prefill import capture_prompt_tail, validate_request_shape
from examples.models.deepseek_v4_flash.weights import ResidentWeightBanks, pack_transposed_expert_weight


class _Layer(torch.nn.Module):
    def forward(self, values):
        return values, None


@pytest.mark.parametrize(
    ("partitioned", "rank", "first", "selected"),
    [(True, 0, 1, []), (True, 1, 1, [0]), (False, 0, 1, [1])],
)
def test_tail_captures_only_live_positions_and_removes_hooks(monkeypatch, partitioned, rank, first, selected):
    module = ModuleType("vllm_ascend.ascend_forward_context")
    monkeypatch.setattr(
        module,
        "get_forward_context",
        lambda: SimpleNamespace(flash_comm_v1_enabled=partitioned),
        raising=False,
    )
    monkeypatch.setitem(sys.modules, module.__name__, module)
    layers = torch.nn.ModuleList([_Layer() for _ in range(4)])
    # For a 129-token prompt the retained interval starts at absolute position 1.
    rows = 1 if partitioned else 2
    values = torch.arange(rows * 4, dtype=torch.float32).reshape(rows, 2, 2)
    with capture_prompt_tail(
        layers, (1, 2, 3), prompt_length=129, chunk_start=0, chunk_length=2, tp_rank=rank
    ) as shard:
        for i, layer in enumerate(layers):
            layer(values + i)
    expected = torch.cat([(values + i).mean(1)[selected] for i in [1, 2, 3]], dim=-1)
    assert shard.first_position == first
    torch.testing.assert_close(shard.hidden(), expected.to(torch.bfloat16), rtol=0, atol=0)
    for layer in layers:
        layer(values)
    assert len(shard.layers) == 3


@pytest.mark.parametrize("length", [3, 4, 127, 128, 129])
@pytest.mark.parametrize("ratio", [1, 4, 128])
def test_native_handoff_retains_live_history_and_only_complete_compressed_rows(ratio, length):
    table = torch.arange(18, 0, -1)
    # Distinct physical pages and tensor identities expose mistaken logical-page and cache-index choices.
    base = torch.arange(19 * 8).reshape(19, 8, 1)
    caches = tuple(base + 512 * i for i in range(6))
    tables = [torch.roll(table, i) for i in range({1: 1, 4: 5, 128: 3}[ratio])]
    rows = native_cache_rows(ratio, caches, tables, prompt_length=length)
    expected = {"raw_kv_pool": (1, -1, range(max(0, length - 128), length))}
    if ratio != 1:
        prefix = "csa" if ratio == 4 else "hca"
        complete = range(length // ratio)
        history = range(max(0, length - (8 if ratio == 4 else 128)), length)
        expected[prefix + "_cmp_kv"] = (0, 0, complete)
        expected[prefix + "_compress_state"] = (2, 1, history)
        if ratio == 4:
            expected.update(
                csa_inner_compress_state=(3, 2, history),
                csa_idx_kv_cache=(4, 3, complete),
                csa_idx_kv_scale=(5, 3, complete),
            )
    assert {r.pool for r in rows} == expected.keys()
    for row in rows:
        i, j, selected = expected[row.pool]
        assert row.positions.tolist() == list(selected)
        assert row.values.flatten().tolist() == [
            int(caches[i][tables[j][pos // 8], pos % 8, 0]) for pos in selected
        ]
    # Simulate vLLM recycling a cache page for another request after prefill.
    caches[1].zero_()
    assert rows[0].values.count_nonzero() == len(rows[0].positions)


def test_native_handoff_rejects_padding_pages_in_live_history():
    cache = torch.zeros(2, 4, 1)
    with pytest.raises(ValueError, match="Unallocated native cache page"):
        native_cache_rows(1, (None, cache), [torch.tensor([0])], prompt_length=1)


def test_weight_bank_handoff_loads_deferred_files_and_reuses_resident_tensors(tmp_path):
    save_file = pytest.importorskip("safetensors.torch").save_file
    small = torch.arange(8, dtype=torch.int8)
    large = torch.arange(256, dtype=torch.int32)
    files = {name: tmp_path / name for name in ("small", "large")}
    save_file({"small": small}, str(files["small"]))
    save_file({"large": large}, str(files["large"]))
    uploads = []

    def upload(tensor):
        uploads.append(tensor.numel())
        return tensor.clone()

    banks = ResidentWeightBanks(files, frozenset({"large"}), torch.device("cpu"), upload)
    assert banks.load(0) == {}
    budget = files["small"].stat().st_size
    assert banks.load(budget - 1) == {}
    first = banks.load(budget)
    assert set(first) == {"small"}
    assert uploads == []
    files["small"].unlink()
    result = banks.load()
    assert result["small"] is first["small"]
    torch.testing.assert_close(result["small"], small)
    torch.testing.assert_close(result["large"], large)
    assert banks.load()["large"] is result["large"]
    assert uploads == [256]


@pytest.mark.parametrize("split_gate_up", [False, True])
def test_pack_transposed_experts_matches_physical_nz_tiles(split_gate_up):
    generator = torch.Generator().manual_seed(7)
    native = torch.randint(-128, 128, (2, 64, 96), dtype=torch.int8, generator=generator)
    for projection in native.chunk(2, dim=2) if split_gate_up else (native,):
        experts, inputs, outputs = projection.shape
        expected = torch.cat(
            [
                projection[expert, col : col + 32, row : row + 16].T.flatten()
                for expert in range(experts)
                for col in range(0, inputs, 32)
                for row in range(0, outputs, 16)
            ]
        ).view(torch.uint8)
        assert torch.equal(pack_transposed_expert_weight(projection), expected)


@pytest.mark.parametrize("shape", [(2, 64), (2, 65, 48), (2, 64, 47), (0, 64, 48)])
def test_pack_transposed_experts_rejects_invalid_shapes(shape):
    with pytest.raises(ValueError):
        pack_transposed_expert_weight(torch.empty(shape, dtype=torch.int8))


@pytest.mark.parametrize("max_tokens", [1, 2, 64])
def test_complete_prompt_supports_native_sample_and_decode(max_tokens):
    validate_request_shape(range(128), 128, max_tokens)


@pytest.mark.parametrize(
    ("prompt_length", "scheduled", "max_tokens"),
    [
        (127, 127, 1),
        (129, 129, 64),
        (128, 64, 64),
        (None, 128, 1),
        (128, 128, 0),
        (128, 128, 65),
        (128, 128, None),
    ],
)
def test_invalid_dspark_request_is_rejected_before_prefill(prompt_length, scheduled, max_tokens):
    prompt = None if prompt_length is None else range(prompt_length)
    with pytest.raises(ValueError, match="DSpark"):
        validate_request_shape(prompt, scheduled, max_tokens)
