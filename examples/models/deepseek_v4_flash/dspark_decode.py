# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind request state and immutable parameters to the two DSpark decode kernels."""

import json
from pathlib import Path

import pypto.torch
import torch
import torch.distributed as dist
from pypto.ir.param_info import _to_torch_dtype
from pypto.pypto_core.ir import ParamDirection
from pypto.runtime.kernel.context import get_process_kernel_state
from safetensors import safe_open

from .dspark_artifacts import load_dspark_kernel
from .dspark_inputs import CACHE_LAYOUT, ROUTED_BANKS
from .dspark_kernel import DSparkRankKernel
from .weights import PackedNZStager, ResidentWeightBanks, upload_packed_nz


class DSparkDecode:
    """Own both kernels, weights and SHMEM windows for one native-to-decode transition."""

    def __init__(self, bundle: Path, scratch: Path, group: dist.ProcessGroup, local_rank: int) -> None:
        self.folder = bundle / "weights"
        self.group = group
        self.rank = dist.get_rank(group)
        self.device = torch.device("npu", local_rank)
        torch.npu.empty_cache()
        pypto.torch.init(
            device=local_rank,
            platform="a2a3",
            runtime="tensormap_and_ringbuffer",
            ring_task_window=131072,
            ring_dep_pool=131072,
            ring_heap=tuple(x << 20 for x in (512, 1024, 1536, 1024)),
        )
        self.state = get_process_kernel_state()
        self.bootstrap, self.decode = (
            DSparkRankKernel(load_dspark_kernel(bundle / phase, scratch / phase), group, local_rank)
            for phase in ("bootstrap", "decode")
        )
        try:
            self.stager = PackedNZStager(self.device, 64 << 20)
        except torch.OutOfMemoryError:
            self.stager = None
        self.shapes = json.loads((self.folder / "scratch.json").read_text())
        self.boot_values = {"rank": self.rank}
        for name in (f"draft-{self.rank}", f"head-{self.rank % 4}", "embed"):
            self._load_file(self.bootstrap, self.boot_values, name)
        self.target_shapes = json.loads((self.folder / "target-shapes.json").read_text())
        files = {
            k: self.folder / f"{k}-{self.rank}.safetensors"
            for k in self.target_shapes
            if k in self.decode.inputs and k not in ROUTED_BANKS
        }
        self.banks = ResidentWeightBanks(
            files,
            frozenset(k for k in files if self.decode.info[k].layout == "NZ"),
            self.device,
            self._upload_nz,
        )
        available = torch.tensor([torch.npu.mem_get_info()[0]], dtype=torch.int64)
        dist.all_reduce(available, op=dist.ReduceOp.MIN, group=group)
        self.banks.load(min(3 << 30, max(0, int(available.item()) - (9 << 30))))

    def _upload_nz(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.stager.upload(tensor) if self.stager else upload_packed_nz(tensor, self.device)

    def _load_file(self, kernel, values, name):
        with safe_open(self.folder / f"{name}.safetensors", framework="pt", device="cpu") as file:
            for key in file.keys():
                if key in values or key not in kernel.inputs:
                    raise ValueError(f"Unexpected or duplicate DSpark parameter {key} in {name}")
                t = file.get_tensor(key)
                values[key] = self._upload_nz(t) if kernel.info[key].layout == "NZ" else t.to(self.device)

    def _allocate_state(self, phase, kernel, values):
        for key in sorted(kernel.inputs - values.keys()):
            param = kernel.info[key]
            if param.direction == ParamDirection.In and not key.startswith("eplb_"):
                raise ValueError(f"Missing {phase} input {key}")
            shape = self.shapes[phase].get(key, param.shape)
            if not shape or min(shape) <= 0:
                raise ValueError(f"Missing concrete {phase} scratch shape for {key}: {shape}")
            values[key] = torch.zeros(shape, device=self.device, dtype=_to_torch_dtype(param.dtype))

    def pack_cache(self, rows):
        cache = {}
        for key, (layers, blocks) in CACHE_LAYOUT.items():
            if self.rank < 4 and len(rows[key]) != layers:
                raise ValueError(f"Expected {layers} native layers for {key}, got {len(rows[key])}")
            param = self.decode.info[key]
            pool = torch.zeros(
                (layers * (blocks + 64), *param.shape[1:]),
                device=self.device,
                dtype=_to_torch_dtype(param.dtype),
            )
            width = pool.shape[1]
            for ordinal, row in enumerate(rows[key]):
                pos = row.positions.to(self.device)
                pool[ordinal * (blocks + 64) + (pos // width) % blocks, pos % width] = row.values.reshape(
                    len(pos), *pool.shape[2:]
                ).to(pool.dtype)
            cache[key] = pool
        return cache

    def start(self, tail: torch.Tensor, token: int, cache: dict, experts: dict) -> None:
        if set(experts) != ROUTED_BANKS or any(
            list(t.shape) != self.target_shapes[k] for k, t in experts.items()
        ):
            raise ValueError("Native expert banks do not match the DSpark decode layout")
        group_id = self.rank // 4
        target = {
            "group_base": 4 * group_id,
            "tp_rank": self.rank % 4,
            "my_rank": self.rank,
            **cache,
            **experts,
        }
        self._load_file(self.decode, target, "input")
        boot = self.boot_values
        descriptors = torch.full((4, 11), -1, dtype=torch.int32)
        if group_id == 0:
            descriptors[0] = torch.tensor([0, 1, 0, 0, 128, 128, 0, 128, 0, 0, 3], dtype=torch.int32)
        sampled = torch.zeros(128, 8, dtype=torch.int32)
        sampled[0, 0] = token
        boot.update(
            full_cos=target["swa_rope_cos_table"],
            full_sin=target["swa_rope_sin_table"],
            state_meta=torch.tensor([[0, 1, 0, 0, 0, 256]], device=self.device, dtype=torch.int32),
            tail=tail.to(self.device),
            positions=torch.arange(128, device=self.device, dtype=torch.int32).view(1, 128),
            sampled_ids=sampled.to(self.device),
            descriptors=descriptors.to(self.device),
        )
        self._allocate_state("bootstrap", self.bootstrap, boot)
        self.bootstrap.submit(boot)
        torch.npu.synchronize()
        for key, value in boot.items():
            if "draft_" + key in self.decode.inputs and key not in {
                "block_tables",
                "draft_token_ids",
                "confidence_probs",
                "head_hidden",
            }:
                target["draft_" + key] = value
        target.update(embed_weight=boot["embedding_weight"], lm_head_weight=boot["lm_head_weight"])
        target.update(self.banks.load())
        for filename in ("global", f"group-{group_id}", f"rank-{self.rank}"):
            self._load_file(self.decode, target, filename)
        self._allocate_state("decode", self.decode, target)
        for key in ("state_meta", "state_tokens"):
            target[key][0].copy_(boot[key][0])
        torch.npu.synchronize()
        dist.barrier(group=self.group)
        self.values = target

    def step(self) -> list[int]:
        self.decode.submit(self.values)
        torch.npu.synchronize()
        with torch.inference_mode(False):
            ids = None
            if self.rank == 0:
                count = int(self.values["accepted_counts"][0].item())
                if 1 <= count <= 8:
                    ids = self.values["accepted_token_ids"][0, :count].cpu().tolist()
            payload = [ids]
            dist.broadcast_object_list(payload, src=0, group=self.group)
        if not payload[0]:
            raise RuntimeError("DSpark returned an invalid acceptance count")
        return payload[0]
