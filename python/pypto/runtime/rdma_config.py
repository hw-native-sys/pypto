# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Project one validated RDMA configuration onto communication domain resources."""

from collections.abc import Mapping
from typing import Any, cast


def normalize_rdma_config(config: Any) -> Any:
    """Reuse Simpler's QP, port, IP-family and address validation."""
    if config is None:
        return None
    from simpler.workspace_config import RdmaConfig  # noqa: PLC0415

    if isinstance(config, Mapping):
        return RdmaConfig(**cast(Mapping[str, Any], config))
    if type(config) is not RdmaConfig:
        raise TypeError("rdma_config must be a Simpler RdmaConfig or its field mapping")
    return config


def project_rdma_config(kwargs: dict[str, Any], config: Any) -> dict[str, Any]:
    """Preserve unrelated domains; RDMA is an isolated DEVICE domain."""
    engines = kwargs.get("workspace_engines", ())
    if "rdma" not in engines:
        return kwargs
    if tuple(engines) != ("rdma",):
        raise ValueError("RDMA requires a dedicated communication domain")
    memory = kwargs.get("memory_source", "device")
    if str(getattr(memory, "name", memory)).lower() != "device":
        raise ValueError("RDMA requires DEVICE windows")
    if config is None:
        return kwargs
    result = dict(kwargs)
    result["workspace_engines"] = {"rdma": config}
    return result
