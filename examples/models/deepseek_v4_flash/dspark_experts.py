# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Convert the native prefill worker's routed experts to rank-local DSpark banks."""

import torch

from .weights import pack_transposed_expert_weight, physical_byte_view


def _write_layer(bank: torch.Tensor, index: int, raw: torch.Tensor) -> None:
    physical_byte_view(bank, index * raw.numel(), raw.numel()).copy_(raw)


def consume_native_expert_weights(
    down_weights: list[torch.Tensor], gate_up_weights: list[torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Consume owned, layer-ordered Ascend W8A8 shards after the last native prefill.

    Each source list must contain exactly the local experts for this EP rank in
    the decoder's order. Releasing these allocations progressively bounds peak
    HBM. The caller must synchronize native work, discard its model references,
    and retire the worker on failure. Native inference cannot resume afterwards.
    """
    import torch_npu  # noqa: PLC0415

    layers = len(down_weights)
    if not layers or len(gate_up_weights) != layers or down_weights[0].ndim != 3:
        raise ValueError("Expected one down and one fused gate/up weight for every layer")
    device = down_weights[0].device
    experts, intermediate, hidden = down_weights[0].shape
    if device.type != "npu" or min(experts, intermediate, hidden) <= 0 or hidden % 32 or intermediate % 32:
        raise ValueError("Expected tile-aligned INT8 expert projections on an NPU")
    for bank, shape in (
        (down_weights, (experts, intermediate, hidden)),
        (gate_up_weights, (experts, hidden, 2 * intermediate)),
    ):
        if any(
            t.device != device
            or t.dtype != torch.int8
            or t.shape != shape
            or int(torch_npu.get_npu_format(t)) != 29
            for t in bank
        ):
            raise ValueError("Native expert shapes, devices, or layouts differ")

    def allocate(rows: int, columns: int) -> torch.Tensor:
        result = torch.ops.npu.empty_with_format(
            [layers * experts, rows, columns], dtype=torch.int8, device=device, acl_format=29
        )
        if result.untyped_storage().nbytes() != result.numel():
            raise ValueError("Unexpected padding in native NZ allocation")
        return result

    stream = torch.npu.current_stream(device)
    down = allocate(hidden, intermediate)
    for layer in reversed(range(layers)):
        source = down_weights.pop()
        dense = torch_npu.npu_format_cast(source, 2)
        raw = pack_transposed_expert_weight(dense)
        _write_layer(down, layer, raw)
        stream.synchronize()
        del source, dense, raw
    torch.npu.empty_cache()

    gate = allocate(intermediate, hidden)
    up_parts = []
    for layer in reversed(range(layers)):
        source = gate_up_weights.pop()
        dense = torch_npu.npu_format_cast(source, 2)
        gate_view, up_view = dense.chunk(2, dim=-1)
        raw = pack_transposed_expert_weight(gate_view)
        _write_layer(gate, layer, raw)
        up_parts.append(pack_transposed_expert_weight(up_view))
        stream.synchronize()
        del source, dense, gate_view, up_view, raw
    torch.npu.empty_cache()

    # Defer this allocation until the fused gate/up source storage is free.
    up = allocate(intermediate, hidden)
    for layer in range(layers):
        raw = up_parts.pop()
        _write_layer(up, layer, raw)
        stream.synchronize()
        del raw
    return {"routed_w1": gate, "routed_w2": down, "routed_w3": up}
