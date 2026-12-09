# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare rank-local DSpark weight banks and transfer physical NZ matrices."""

from collections.abc import Callable, Mapping
from pathlib import Path

import torch


def pack_transposed_expert_weight(native_nd: torch.Tensor) -> torch.Tensor:
    """Return the DSpark NZ bytes for an Ascend W8A8 [expert, input, output] view.

    The caller casts the native matrix to ND and splits any fused gate/up on
    its output dimension first. A strided slice and a standalone projection
    follow the same layout.
    """
    if native_nd.ndim != 3 or native_nd.dtype != torch.int8:
        raise ValueError("Expected a three-dimensional INT8 expert weight")
    experts, inputs, outputs = native_nd.shape
    if min(experts, inputs, outputs) <= 0 or inputs % 32 or outputs % 16:
        raise ValueError("Expert dimensions must contain whole 16 by 32 NZ tiles")
    # Each 32-byte line holds inputs for one output. NZ stores column tiles first.
    logical = native_nd.transpose(1, 2)
    tiles = logical.reshape(experts, outputs // 16, 16, inputs // 32, 32)
    return tiles.permute(0, 3, 1, 2, 4).contiguous().reshape(-1).view(torch.uint8)


def physical_byte_view(tensor: torch.Tensor, offset: int, length: int) -> torch.Tensor:
    """Borrow a bounded ND view; the caller must keep the owning tensor alive."""
    import torch_npu  # noqa: PLC0415

    if offset < 0 or length <= 0 or offset + length > tensor.untyped_storage().nbytes():
        raise ValueError("Physical byte view exceeds the owning allocation")
    pointer = tensor.data_ptr() + offset
    storage = torch_npu._C._construct_storage_from_data_pointer(pointer, tensor.device, length)
    metadata = {
        "data_ptr": pointer,
        "nbytes": length,
        "size": (length,),
        "stride": (1,),
        "dtype": torch.uint8,
        "device": tensor.device,
        "storage_offset": 0,
    }
    return torch_npu._C._construct_NPU_Tensor_From_Storage_And_Metadata(metadata, storage)


def _allocate_packed_nz(source: torch.Tensor, device: torch.device) -> torch.Tensor:
    if source.device.type != "cpu" or not source.is_contiguous():
        raise ValueError("Packed NZ upload requires a contiguous CPU tensor")
    target = torch.ops.npu.empty_with_format(
        list(source.shape), dtype=source.dtype, device=device, acl_format=29
    )
    if target.untyped_storage().nbytes() != source.nbytes:
        raise ValueError("Packed checkpoint bytes do not match native NZ storage size")
    return target


def upload_packed_nz(source: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Upload physical bytes into native NZ storage without a second NZ packing.

    The caller must validate the sidecar format and checkpoint fingerprint.
    Bounded ND aliases transfer bytes without interpreting the NZ layout.
    This also avoids copy_memory_'s signed 32-bit element count for large
    expert stacks. Each synchronous copy retains the native NZ allocation.
    """
    target = _allocate_packed_nz(source, device)
    raw = source.view(torch.uint8).reshape(-1)
    chunk_bytes = 256 << 20
    for offset in range(0, source.nbytes, chunk_bytes):
        length = min(chunk_bytes, source.nbytes - offset)
        physical_byte_view(target, offset, length).copy_(raw[offset : offset + length])
    return target


class PackedNZStager:
    """Pipeline large CPU-to-NPU copies with two reusable, bounded pinned buffers.

    Use on one worker stream. Finish each upload before exposing its result so
    the borrowed physical views, the allocation, and the host slabs stay live.
    """

    def __init__(self, device: torch.device, chunk_bytes: int) -> None:
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        self.device = device
        self.chunk_bytes = chunk_bytes
        self.buffers = [torch.empty(chunk_bytes, dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        self.events = [torch.npu.Event() for _ in self.buffers]

    def upload(self, source: torch.Tensor) -> torch.Tensor:
        if source.nbytes <= self.chunk_bytes:
            return upload_packed_nz(source, self.device)
        target = _allocate_packed_nz(source, self.device)
        raw = source.view(torch.uint8).reshape(-1)
        stream = torch.npu.current_stream(self.device)
        try:
            for block, offset in enumerate(range(0, raw.numel(), self.chunk_bytes)):
                index = block % len(self.buffers)
                if block >= len(self.buffers):
                    self.events[index].synchronize()
                size = min(self.chunk_bytes, raw.numel() - offset)
                slab = self.buffers[index][:size]
                slab.copy_(raw[offset : offset + size])
                physical_byte_view(target, offset, size).copy_(slab, non_blocking=True)
                self.events[index].record(stream)
        finally:
            stream.synchronize()
        return target


class ResidentWeightBanks:
    """Retain this rank's immutable DSpark weights across the native prefill handoff.

    Each file holds one validated, rank-local tensor named by its bank key.
    The caller supplies the NZ keys from compiler metadata and budgets only
    unused device memory after reserving native prefill workspace.
    """

    def __init__(
        self,
        files: Mapping[str, Path],
        nz_keys: frozenset[str],
        device: torch.device,
        upload_nz: Callable[[torch.Tensor], torch.Tensor],
    ) -> None:
        if not nz_keys <= files.keys():
            raise ValueError("Unknown NZ weight bank")
        self.files = dict(files)
        self.nz_keys = nz_keys
        self.device = device
        self.upload_nz = upload_nz
        self.resident: dict[str, torch.Tensor] = {}

    def load(self, budget_bytes: int | None = None) -> dict[str, torch.Tensor]:
        """Load missing weights up to the additional budget, or all if omitted."""
        from safetensors import safe_open  # noqa: PLC0415

        if budget_bytes is not None and budget_bytes < 0:
            raise ValueError("Weight upload budget must be nonnegative")
        pending = [(key, path.stat().st_size) for key, path in self.files.items() if key not in self.resident]
        for key, size in sorted(pending, key=lambda entry: entry[1], reverse=True):
            if budget_bytes is not None and size > budget_bytes:
                continue
            with safe_open(str(self.files[key]), framework="pt", device="cpu") as file:
                tensor = file.get_tensor(key)
                self.resident[key] = self.upload_nz(tensor) if key in self.nz_keys else tensor.to(self.device)
            if budget_bytes is not None:
                budget_bytes -= size
        return dict(self.resident)
