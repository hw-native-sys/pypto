# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare immutable rank-local parameters and the single-request decode layout."""

import hashlib
import json
import tempfile
from pathlib import Path

import torch
from safetensors.torch import save_file

ROUTED_BANKS = frozenset({"routed_w1", "routed_w2", "routed_w3"})
# (layer count, live blocks per layer). Each padded request has a separate filler block.
CACHE_LAYOUT = {
    "raw_kv_pool": (43, 8),
    "csa_cmp_kv": (21, 2),
    "csa_idx_kv_cache": (21, 2),
    "csa_idx_kv_scale": (21, 2),
    "hca_cmp_kv": (20, 2),
    "hca_compress_state": (20, 32),
    "csa_compress_state": (21, 8),
    "csa_inner_compress_state": (21, 8),
}


def checkpoint_fingerprint(model: Path) -> str:
    """Identify the checkpoint using its config, weight index and shard size/mtime."""
    index = (model / "model.safetensors.index.json").read_bytes()
    digest = hashlib.sha256((model / "config.json").read_bytes())
    digest.update(index)
    for filename in sorted(set(json.loads(index)["weight_map"].values())):
        stat = (model / filename).stat()
        digest.update(f"{filename}:{stat.st_size}:{stat.st_mtime_ns}\n".encode())
    return digest.hexdigest()


def _save_weights(model: Path, dest: Path) -> None:
    from pypto_serving.model.common.weights.nz import pack_nz  # noqa: PLC0415
    from pypto_serving.model.deepseek_dspark.weight_loader import DSparkWeightStore  # noqa: PLC0415

    config = json.loads((model / "config.json").read_text())
    store = DSparkWeightStore(
        model_dir=str(model),
        weight_map=json.loads((model / "model.safetensors.index.json").read_text())["weight_map"],
    )
    store.validate_drafter_startup_contract(n_routed_experts=config["n_routed_experts"])
    draft = store.load_drafter_weights(ranks=8, n_routed_experts=config["n_routed_experts"]).tensors
    for rank in range(8):
        save_file(
            {k: t[rank].contiguous() for k, t in draft.items()}, str(dest / f"draft-{rank}.safetensors")
        )
    del draft
    common = store.load_packed_global_weights(ranks=4)
    save_file(
        {"embedding_weight": common.embed_weight.to(torch.bfloat16).contiguous()},
        str(dest / "embed.safetensors"),
    )
    heads = pack_nz(
        common.lm_head_weight[:, : common.lm_head_layout.vocab_per_rank].to(torch.bfloat16).contiguous()
    )
    for rank in range(4):
        save_file({"lm_head_weight": heads[rank]}, str(dest / f"head-{rank}.safetensors"))
    save_file(
        {
            k: getattr(common, "final_norm_weight" if k == "final_norm_w" else k).contiguous()
            for k in ("hc_head_fn", "hc_head_scale", "hc_head_base", "final_norm_w")
        },
        str(dest / "global.safetensors"),
    )
    del common, heads
    banks = store.load_stacked_layer_weights(
        ranks=8,
        n_routed_experts=config["n_routed_experts"],
        num_hash_layers=config["num_hash_layers"],
        compress_ratios=config["compress_ratios"][:43],
    ).tensors
    shapes = {}
    for name, bank in banks.items():
        shapes[name] = list(bank.shape[1:])
        if name not in ROUTED_BANKS:
            for rank in range(8):
                save_file({name: bank[rank].contiguous()}, str(dest / f"{name}-{rank}.safetensors"))
    (dest / "target-shapes.json").write_text(json.dumps(shapes))


def _save_metadata(dest: Path) -> None:
    from config import FLASH  # noqa: PLC0415
    from pypto_serving.model.deepseek_dspark.npu_runner import (  # noqa: PLC0415
        DSPARK_DECODE_CMP_C4_TABLE_BLOCKS,
        DSPARK_DECODE_HCA_CMP_TABLE_BLOCKS,
        DSPARK_DECODE_ORI_TABLE_BLOCKS,
        DSPARK_DRAFTER_FILLER_BLOCK_BASE,
    )
    from pypto_serving.model.deepseek_dspark.task_args import (  # noqa: PLC0415
        bootstrap_metadata_specs,
        decode_scratch_specs,
    )
    from utils import token_local_rope  # noqa: PLC0415

    base = {}
    for n, r in [("swa", 0), ("ratio4", 4), ("ratio128", 128)]:
        c, s = token_local_rope(FLASH, r, torch.arange(256), max_seq_len=256)
        base[n + "_rope_cos_table"] = c.contiguous()
        base[n + "_rope_sin_table"] = s.contiguous()
    base["num_tokens_per_owner"] = torch.tensor([8, 0, 0, 0, 0, 0, 0, 0], dtype=torch.int32)
    base["grammar_mask"] = torch.full((128, 160, 64), -1, dtype=torch.int16)
    base["valid_draft_counts"] = torch.full((64,), 7, dtype=torch.int32)
    tabs = {
        "ori": ("raw_kv_pool", DSPARK_DECODE_ORI_TABLE_BLOCKS),
        "csa_cmp": ("csa_cmp_kv", DSPARK_DECODE_CMP_C4_TABLE_BLOCKS),
        "idx": ("csa_idx_kv_cache", DSPARK_DECODE_CMP_C4_TABLE_BLOCKS),
        "hca_cmp": ("hca_cmp_kv", DSPARK_DECODE_HCA_CMP_TABLE_BLOCKS),
        "hca_state": ("hca_compress_state", 32),
        "csa_state": ("csa_compress_state", 8),
        "csa_inner_state": ("csa_inner_compress_state", 8),
    }
    for group in range(2):
        data = {}
        for key, (pool_name, width) in tabs.items():
            n = CACHE_LAYOUT[pool_name][1]
            t = (n + torch.arange(64, dtype=torch.int32)).reshape(64, 1).expand(64, width).clone()
            if group == 0:
                t[0] = torch.arange(width, dtype=torch.int32) % n
            data["group_" + key + "_block_table"] = t
        for n in ["group_state_slot_ids", "group_state_generations"]:
            t = torch.full((64,), -1, dtype=torch.int32)
            if group == 0:
                t[0] = int(n.endswith("generations"))
            data[n] = t
        save_file(data, str(dest / f"group-{group}.safetensors"))
        for rr in range(4):
            rank = group * 4 + rr
            extra = {}
            for local_key, group_key in [
                ("csa_cmp_block_table", "group_csa_cmp_block_table"),
                ("csa_idx_block_table", "group_idx_block_table"),
                ("hca_cmp_block_table", "group_hca_cmp_block_table"),
                ("state_slot_ids", "group_state_slot_ids"),
                ("state_generations", "group_state_generations"),
            ]:
                extra[local_key] = data[group_key][rr * 16 : rr * 16 + 16].clone()
            tables = torch.empty((3, 4, 32768), dtype=torch.int32)
            for i in range(3):
                logical = torch.arange(32768, dtype=torch.int32) + 7 * i
                tables[i] = (DSPARK_DRAFTER_FILLER_BLOCK_BASE + logical % 6).expand(4, 32768)
                if rank == 0:
                    tables[i, 0] = logical % 6
            extra["draft_block_tables"] = tables
            save_file(extra, str(dest / f"rank-{rank}.safetensors"))
    save_file(base, str(dest / "input.safetensors"))
    decode_shapes = {k: list(shape[1:]) for k, (shape, dtype) in decode_scratch_specs(8).items()}
    decode_shapes.update(
        draft_initial_hidden=[128, 4, 4096],
        draft_head_hidden=[4, 7, 4096],
        draft_draft_token_ids=[4, 7],
        draft_confidence_probs=[4, 7],
    )
    boot_shapes = {key: list(shape[1:]) for key, (shape, _) in bootstrap_metadata_specs(8).items()}
    boot_shapes.update(
        next_prefill_tokens=[4],
        context_hidden=[128, 12288],
        initial_hidden=[128, 4, 4096],
        head_hidden=[4, 7, 4096],
        draft_token_ids=[4, 7],
        confidence_probs=[4, 7],
        state_tokens=[1, 8],
    )
    (dest / "scratch.json").write_text(json.dumps({"bootstrap": boot_shapes, "decode": decode_shapes}))


def prepare_inputs(model: Path, output: Path) -> None:
    """Publish a complete set atomically after every rank's files are written."""
    output.mkdir(parents=True, exist_ok=True)
    target = output / "weights"
    if target.exists():
        raise FileExistsError(f"Choose an output directory without an existing weights bundle: {target}")
    fingerprint = checkpoint_fingerprint(model)
    with tempfile.TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp) / "weights"
        stage.mkdir()
        _save_metadata(stage)
        _save_weights(model, stage)
        if checkpoint_fingerprint(model) != fingerprint:
            raise ValueError("Checkpoint changed during DSpark preparation")
        (stage / "checkpoint.sha256").write_text(fingerprint)
        stage.rename(target)
