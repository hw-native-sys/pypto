# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Lower PyPTO Pro device-callable v1 to single-block A5 HBG and TMR tasks."""

import re
from typing import Any

from pypto.jit.external.contracts import Core, KernelRequest, PreparedKernel, SourceArtifact, TensorSpec
from pypto.jit.external.identity import prepared_digest
from pypto.jit.external.providers.pypto_pro import ABI_NAME, _native_abi, _prepare_export, _validate_inputs
from pypto.jit.external.validation import ContractError
from pypto.pypto_core import DataType

from ._a5_device_callable import callback_source
from .external_bridge import ExternalTask, RuntimeTarget, validate_target
from .tmr_bridge import _CAPABILITIES, _DTYPES, _file, _preflight, _slots, _validate_parameters

# Keep INDEX distinct in JIT signatures while using its int64_t runtime storage.
_PRO_DTYPES = {**_DTYPES, DataType.INDEX: "INT64"}


def _validate(prepared: PreparedKernel, target: RuntimeTarget) -> None:
    validate_target(prepared, target)
    if target.runtime not in ("host_build_graph", "tmr") or (
        target.version,
        target.compile_target.architecture,
        target.compile_target.compiler,
        prepared.native_abi.name,
        prepared.native_abi.version,
    ) != ("1", "a5", "ccec", ABI_NAME, 1):
        raise ContractError("PyPTO Pro bridge requires device_callable v1 and HBG or TMR v1 on a5/ccec")
    execution = prepared.execution
    if (execution.cores, execution.aiv_lanes) not in (
        ((Core.AIC,), 0),
        ((Core.AIV,), 1),
        ((Core.AIC, Core.AIV), 2),
    ) or any((execution.full_residency, execution.sync_start, execution.logical_launch_context)):
        raise ContractError("PyPTO Pro bridge requires AIC, AIV, or one hardware-paired AIC/two-AIV group")
    if prepared.contract.required_capabilities - _CAPABILITIES:
        raise ContractError("PyPTO Pro bridge has unsupported required capabilities")
    symbol = prepared.artifact.symbol
    if re.fullmatch(r"[A-Za-z_][A-Za-z_0-9]*", symbol) is None or symbol == "kernel_entry":
        raise ContractError(f"PyPTO Pro: invalid or reserved entry symbol {symbol!r}")
    if prepared.artifact.entry != "pro.hpp":
        raise ContractError("PyPTO Pro: expected artifact entry pro.hpp")
    _validate_inputs(prepared.request)
    if prepared.native_abi != _native_abi(prepared.request):
        raise ContractError(
            "PyPTO Pro: native ABI differs from the ordered view pointer and scalar signature"
        )
    _validate_parameters(prepared, dtypes=_PRO_DTYPES)
    tensors, scalars = _slots(prepared)
    if len(tensors) > 32 or len(scalars) > 16:
        raise ContractError("PyPTO Pro: runtime supports at most 32 tensors and 16 scalars")


def _call_adapter(prepared: PreparedKernel, digest: str, *, host_graph: bool) -> SourceArtifact:
    namespace = f"pypto_pro_{digest}"
    symbol = prepared.artifact.symbol
    tensor_type = "simpler::hbg::Tensor" if host_graph else "simpler::tmr::Tensor"
    tensors, scalars = _slots(prepared)
    # The executor groups tensors before scalars. Restore the export's logical
    # order and apply start_offset exactly once in units of the element type.
    types: list[str] = []
    body: list[str] = []
    arguments: list[str] = []
    for i, parameter in enumerate(prepared.request.parameters):
        spec = parameter.type
        ctype = spec.dtype.to_c_type_string()
        if isinstance(spec, TensorSpec):
            types.append(f"__gm__ {ctype}*")
            body.append(
                f"    const auto& t{i} = *reinterpret_cast<__gm__ {tensor_type}*>(args[{tensors[i]}]);"
            )
            arguments.append(f"(reinterpret_cast<__gm__ {ctype}*>(t{i}.buffer.addr) + t{i}.start_offset)")
        else:
            types.append(ctype)
            body.append(f"    const uint64_t bits{i} = uint64_t(args[{len(tensors) + scalars[i]}]);")
            if spec.dtype == DataType.BOOL:
                # A raw noncanonical bool byte would be undefined behavior.
                body.append(f"    bool a{i} = (bits{i} & 255ULL) != 0;")
            else:
                body += [
                    f"    {ctype} a{i};",
                    f"    __builtin_memcpy(&a{i}, &bits{i}, sizeof(a{i}));",
                ]
            arguments.append(f"a{i}")
    lines = [
        "#pragma once",
        "#include <cstdint>",
        "#include <type_traits>",
        '#include "host_build_graph/tensor.h"'
        if host_graph
        else '#include "tensormap_and_ringbuffer/tensor.h"',
        '#include "native/pro.hpp"',
        f"namespace {namespace} {{",
        f"using ProEntry = void({', '.join(types)});",
        f'static_assert(std::is_same_v<decltype(::{symbol}), ProEntry>, "Pro entry signature mismatch");',
        "__aicore__ inline void invoke(__gm__ int64_t* args) {",
        *body,
        f"    ::{symbol}({', '.join(arguments)});",
        "}",
        "}",
        "",
    ]
    files = tuple(_file(f"native/{f.path}", f.content) for f in prepared.artifact.files)
    return SourceArtifact(
        (*files, _file("pro_call.hpp", "\n".join(lines).encode())),
        "pro_call.hpp",
        f"{namespace}::invoke",
        tuple(f"native/{p}" for p in prepared.artifact.include_dirs),
    )


def lower(prepared: PreparedKernel, target: RuntimeTarget) -> ExternalTask:
    """Validate an owned export and generate the device callback and host checks."""
    _validate(prepared, target)
    host_graph = target.runtime == "host_build_graph"
    digest = prepared_digest(prepared)
    adapter = _call_adapter(prepared, digest, host_graph=host_graph)
    check = f"pypto_pro_check_{digest}"
    preflight = _preflight(prepared, check, dtypes=_PRO_DTYPES, view_pointer=True, non_overlapping=True)
    return ExternalTask(
        callback_source(adapter),
        prepared,
        target,
        "hbg-pypto-pro-1" if host_graph else "tmr-pypto-pro-1",
        preflight,
        check,
        "a5-text-only",
    )


def prepare_task(request: KernelRequest, export: Any, *, runtime: str = "host_build_graph") -> ExternalTask:
    """Lower an existing DeviceCallable without importing its compiler."""
    target = RuntimeTarget(runtime, "1", request.target, frozenset({(ABI_NAME, 1)}), _CAPABILITIES)
    return lower(_prepare_export(export, request), target)
