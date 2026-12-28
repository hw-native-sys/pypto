# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PyPTO Backend module - SoC hierarchy and backend implementations."""

from pypto.pypto_core.backend import (
    # Backend type and implementations
    Backend,
    Backend910,
    Backend950,
    BackendCapability,
    BackendLoweringOptions,
    BackendType,
    Cluster,
    Core,
    Die,
    LayoutAny,
    LayoutOneOf,
    LayoutPattern,
    LayoutSameAs,
    LayoutSlot,
    LayoutTransposeOf,
    # Components
    Mem,
    OpScratchPlan,
    OpScratchStatus,
    OpSupportResult,
    OpSupportStatus,
    SoC,
    TileScratchSpec,
    get_backend,
    # Backend configuration
    get_backend_instance,
    get_backend_type,
    get_buffer_elementwise_recipe_names,
    get_built_in_backends,
    get_input_tile_layout,
    is_backend_configured,
    reset_for_testing,
    set_backend_type,
)

__all__ = [
    "Mem",
    "Core",
    "Cluster",
    "Die",
    "SoC",
    "LayoutAny",
    "LayoutOneOf",
    "LayoutPattern",
    "LayoutSameAs",
    "LayoutSlot",
    "LayoutTransposeOf",
    "OpScratchPlan",
    "OpScratchStatus",
    "OpSupportResult",
    "OpSupportStatus",
    "TileScratchSpec",
    "Backend",
    "Backend910",
    "Backend950",
    "BackendCapability",
    "get_built_in_backends",
    "BackendLoweringOptions",
    "BackendType",
    "set_backend_type",
    "get_backend_type",
    "get_backend_instance",
    "get_backend",
    "get_buffer_elementwise_recipe_names",
    "get_input_tile_layout",
    "is_backend_configured",
    "reset_for_testing",
]
