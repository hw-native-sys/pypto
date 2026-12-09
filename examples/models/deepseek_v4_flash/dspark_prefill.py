# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Capture one prompt's rank-local hidden rows for the DSpark drafter."""

from collections.abc import Iterator, Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

import torch
from torch import nn


def validate_request_shape(prompt: Sequence[int] | None, scheduled: int, max_tokens: int | None) -> None:
    """Check the compiled batch and prompt dimensions before native model execution."""
    if scheduled != 128 or prompt is None or len(prompt) != 128:
        raise ValueError("DSpark requires one complete 128-token prompt")
    if max_tokens is None or not 1 <= max_tokens <= 64:
        raise ValueError("DSpark supports 1 to 64 generated tokens")


@dataclass
class PromptTailShard:
    """Absolute prompt position of the first row, and the three hidden projections."""

    first_position: int
    layers: list[torch.Tensor]

    def hidden(self) -> torch.Tensor:
        if len(self.layers) != 3:
            raise RuntimeError(f"Expected three DSpark target layers, captured {len(self.layers)}")
        return torch.cat(self.layers, dim=-1)


@contextmanager
def capture_prompt_tail(
    layers: nn.ModuleList,
    target_layers: Sequence[int],
    *,
    prompt_length: int,
    chunk_start: int,
    chunk_length: int,
    tp_rank: int,
) -> Iterator[PromptTailShard]:
    """Capture the overlap of a single-request prefill chunk with the last 128 prompt positions.

    FlashComm1 splits padded token rows across TP ranks. Keep the local intersection on
    device so the consumer can address it by absolute position without another collective.
    Hooks only observe the supplied forward and are removed even when it raises.
    """
    from vllm_ascend.ascend_forward_context import get_forward_context  # noqa: PLC0415

    if len(target_layers) != 3 or tuple(target_layers) != tuple(range(len(layers) - 3, len(layers))):
        raise ValueError(f"Invalid DSpark target layers {target_layers} for {len(layers)} layers")
    if chunk_length <= 0 or chunk_start < 0 or chunk_start + chunk_length > prompt_length:
        raise ValueError("Invalid chunk bounds for the prompt")
    shard = PromptTailShard(first_position=chunk_start, layers=[])

    def capture(layer: nn.Module, inputs: tuple, output: tuple[torch.Tensor, torch.Tensor]) -> None:
        states = output[0]
        if states.ndim != 3:
            raise ValueError(f"Expected [tokens, HC streams, hidden], got {tuple(states.shape)}")
        ctx = get_forward_context()
        partitioned = ctx is not None and ctx.flash_comm_v1_enabled
        local_start = chunk_start + (tp_rank * states.shape[0] if partitioned else 0)
        end = min(chunk_start + chunk_length, local_start + states.shape[0])
        start = min(end, max(prompt_length - 128, local_start))
        shard.first_position = start
        selected = states[max(0, start - local_start) : max(0, end - local_start)]
        shard.layers.append(selected.mean(dim=1, dtype=torch.float32).to(torch.bfloat16))

    with ExitStack() as stack:
        for index in target_layers:
            stack.callback(layers[index].register_forward_hook(capture).remove)
        yield shard
