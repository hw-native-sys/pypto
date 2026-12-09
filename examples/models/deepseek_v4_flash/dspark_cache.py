# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Transfer live cache rows between the native and DSpark page layouts."""

from dataclasses import dataclass

import torch


@dataclass
class NativeCacheRows:
    """Logical row numbers and values that must survive release of the native cache."""

    pool: str
    positions: torch.Tensor
    values: torch.Tensor


def native_cache_rows(
    compress_ratio: int,
    caches: tuple[torch.Tensor | None, ...],
    block_tables: list[torch.Tensor],
    *,
    prompt_length: int,
) -> list[NativeCacheRows]:
    """Read one request after native DSA finishes the final prompt chunk.

    The cache tuple and sorted metadata order follow vLLM Ascend's DSA forward.
    Compressed KV and indexer rows use completed compression groups as their
    logical positions. Compressor history and sliding-window KV use token positions.
    Returned rows own their storage. Other requests may continue using the source pools.
    """
    if prompt_length <= 0 or compress_ratio not in (0, 1, 4, 128):
        raise ValueError("Expected a nonempty prompt and a DSpark compression ratio")
    end = prompt_length

    def select(pool: str, cache_index: int, table_index: int, start: int, stop: int) -> NativeCacheRows:
        tensor = caches[cache_index]
        if tensor is None:
            raise ValueError(f"Missing native cache for {pool}")
        table = block_tables[table_index]
        if table.ndim != 1:
            raise ValueError("Expected a single request's logical block table")
        positions = torch.arange(start, stop, device=table.device, dtype=torch.long)
        page_ids = table[positions // tensor.shape[1]].long()
        # Native vLLM reserves page zero for padding. It carries no request state.
        if torch.any((page_ids <= 0) | (page_ids >= tensor.shape[0])).item():
            raise ValueError(f"Unallocated native cache page for {pool}")
        pages = page_ids.to(tensor.device)
        offsets = (positions % tensor.shape[1]).to(tensor.device)
        return NativeCacheRows(pool, positions, tensor[pages, offsets])

    result = [select("raw_kv_pool", 1, -1, max(0, end - 128), end)]
    if compress_ratio in (4, 128):
        csa = compress_ratio == 4
        stop = end // compress_ratio
        history_start = max(0, end - (8 if csa else 128))
        result.append(select("csa_cmp_kv" if csa else "hca_cmp_kv", 0, 0, 0, stop))
        result.append(select("csa_compress_state" if csa else "hca_compress_state", 2, 1, history_start, end))
        if csa:
            result.append(select("csa_inner_compress_state", 3, 2, history_start, end))
            result.append(select("csa_idx_kv_cache", 4, 3, 0, stop))
            result.append(select("csa_idx_kv_scale", 5, 3, 0, stop))
    return result
