# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Upload checkpoint sidecar matrices already stored in physical NZ order."""

import torch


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


def upload_packed_nz(source: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Upload physical bytes into native NZ storage without a second NZ packing.

    The caller must validate the sidecar format and checkpoint fingerprint.
    Bounded ND aliases transfer bytes without interpreting the NZ layout.
    This also avoids copy_memory_'s signed 32-bit element count for large
    expert stacks. Each synchronous copy retains the native NZ allocation.
    """
    if source.device.type != "cpu" or not source.is_contiguous():
        raise ValueError("Packed NZ upload requires a contiguous CPU tensor")
    target = torch.ops.npu.empty_with_format(
        list(source.shape), dtype=source.dtype, device=device, acl_format=29
    )
    if target.untyped_storage().nbytes() != source.nbytes:
        raise ValueError("Packed checkpoint bytes do not match native NZ storage size")
    raw = source.view(torch.uint8).reshape(-1)
    chunk_bytes = 256 << 20
    for offset in range(0, source.nbytes, chunk_bytes):
        length = min(chunk_bytes, source.nbytes - offset)
        physical_byte_view(target, offset, length).copy_(raw[offset : offset + length])
    return target
