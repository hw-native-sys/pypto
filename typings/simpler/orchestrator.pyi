# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Orchestrator APIs inspected during Host-domain artifact loading."""

from collections.abc import Callable, Sequence
from typing import Any

from _task_interface import TaskHandle

from .buffer import HostTensorView, Tensor
from .task_interface import CallConfig, GroupTaskArgs, TaskArgs

class Orchestrator:
    def host_view(self, tensor: Tensor) -> memoryview | HostTensorView: ...
    def get_tensor_data(self, tensor: Tensor, indices: tuple[int, ...]) -> int | float: ...
    def set_tensor_data(self, tensor: Tensor, indices: tuple[int, ...], value: int | float) -> None: ...
    def submit_next_level_group(
        self,
        callable_handle: Any,
        args_list: list[TaskArgs] | GroupTaskArgs,
        config: CallConfig | None = None,
        *,
        workers: list[int],
        ccu_bindings: Any = None,
    ) -> TaskHandle: ...
    def allocate_domain(
        self,
        *,
        name: str,
        members: Sequence[Any] | None = None,
        window_size: int,
        buffers: Sequence[Any] = (),
        retain_after_run: bool = False,
        workers: Sequence[int] | None = None,
        workspace_engines: Sequence[str] = (),
        memory_source: Any = ...,
        initializer: Callable[[Any], None] | None = None,
    ) -> Any: ...
    def get_or_allocate_domain(
        self,
        *,
        name: str,
        members: Sequence[Any],
        window_size: int,
        buffers: Sequence[Any] = (),
        retain_after_run: bool = False,
        workspace_engines: Sequence[str] = (),
        memory_source: Any = ...,
        initializer: Callable[[Any], None] | None = None,
    ) -> Any: ...
