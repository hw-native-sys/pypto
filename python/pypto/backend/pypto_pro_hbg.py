# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Bind a single-block PyPTO Pro callable to the A5 HBG resident executor."""

import re
from typing import Any

from pypto.jit.external.contracts import (
    ABIParameter,
    ABIValue,
    Access,
    Completion,
    Core,
    Coverage,
    ExecutionRequirements,
    KernelContract,
    KernelRequest,
    NativeABI,
    PreparationIdentity,
    PreparedKernel,
    SourceArtifact,
    TensorEffect,
    TensorSpec,
    WritebackBinding,
)
from pypto.jit.external.identity import prepared_digest
from pypto.jit.external.validation import ContractError
from pypto.pypto_core.ir import TensorLayout

from ._a5_device_callable import callback_source, packed_nd_view
from .external_bridge import ExternalTask, RuntimeTarget, validate_target
from .tmr_bridge import _CAPABILITIES, _file, _preflight, _slots, _validate_parameters

_ABI = "pypto_pro.device_callable"


def _native_abi(request: KernelRequest) -> NativeABI:
    fields: list[ABIParameter] = []
    for index, parameter in enumerate(request.parameters):
        if isinstance(parameter.type, TensorSpec):
            fields.append(ABIParameter(index, ABIValue.VIEW_POINTER, 8, 8))
        else:
            width = parameter.type.dtype.get_byte()
            fields.append(ABIParameter(index, ABIValue.SCALAR, width, width))
    return NativeABI(_ABI, 1, tuple(fields))


def prepare_task(request: KernelRequest, export: Any) -> ExternalTask:
    if type(export.abi_version) is not int or export.abi_version != 1:
        raise ContractError("unsupported PyPTO Pro device ABI")
    if len(request.parameters) != len(export.parameters) or request.constants or request.options:
        raise ContractError("PyPTO Pro signature does not match the call")
    topologies = {("aic",): (Core.AIC,), ("aiv",): (Core.AIV,), ("aic", "aiv"): (Core.AIC, Core.AIV)}
    cores = topologies.get(export.cores)
    if cores is None:
        raise ContractError("unsupported PyPTO Pro core topology")
    effects: list[TensorEffect] = []
    writebacks: list[WritebackBinding] = []
    for i, (parameter, native) in enumerate(zip(request.parameters, export.parameters, strict=True)):
        spec = parameter.type
        if parameter.name != native.name or spec.dtype.to_c_type_string() != native.dtype:
            raise ContractError(f"PyPTO Pro parameter name or dtype mismatch at {parameter.name}")
        if isinstance(spec, TensorSpec):
            if spec.shape != native.shape or spec.layout != TensorLayout.ND:
                raise ContractError(f"PyPTO Pro requires the exported packed ND shape for {parameter.name}")
            try:
                access = Access(native.access)
            except ValueError as exc:
                raise ContractError(f"invalid PyPTO Pro tensor access {native.access!r}") from exc
            if access not in (Access.READ, Access.WRITE, Access.READ_WRITE):
                raise ContractError(f"invalid PyPTO Pro tensor access {native.access!r}")
            written = access != Access.READ
            effects.append(TensorEffect(i, access, Coverage.UNKNOWN if written else Coverage.NONE))
            if written:
                writebacks.append(WritebackBinding(i))
        elif native.shape is not None or native.access != "scalar":
            raise ContractError(f"PyPTO Pro scalar mismatch for {parameter.name}")
    entry = _file("pro.hpp", export.source.encode())
    files = (entry, *(_file(f"include/{name}", data) for name, data in export.headers))
    prepared = PreparedKernel(
        request,
        KernelContract(request.parameters, tuple(effects), writebacks=tuple(writebacks)),
        SourceArtifact(files, entry.path, export.symbol, ("include",) if export.headers else ()),
        _native_abi(request),
        ExecutionRequirements(
            cores, 2 if len(cores) == 2 else int(Core.AIV in cores), Completion.ENTRY_RETURN
        ),
        PreparationIdentity("pypto_pro", export.compiler_version, "1", entry.sha256, False),
    )
    return lower(
        prepared,
        RuntimeTarget("host_build_graph", "1", request.target, frozenset({(_ABI, 1)}), _CAPABILITIES),
    )


def lower(prepared: PreparedKernel, target: RuntimeTarget) -> ExternalTask:
    validate_target(prepared, target)
    if (
        target.runtime,
        target.version,
        target.compile_target.architecture,
        target.compile_target.compiler,
        prepared.native_abi.name,
        prepared.native_abi.version,
    ) != ("host_build_graph", "1", "a5", "ccec", _ABI, 1):
        raise ContractError("PyPTO Pro requires its v1 ABI on A5 HBG")
    if not re.fullmatch(r"[a-zA-Z_][a-zA-Z_0-9]*", prepared.artifact.symbol):
        raise ContractError("invalid PyPTO Pro entry symbol")
    if prepared.artifact.entry != "pro.hpp":
        raise ContractError("invalid PyPTO Pro source entry")
    for parameter in prepared.contract.parameters:
        spec = parameter.type
        if isinstance(spec, TensorSpec):
            if spec.strides != packed_nd_view(spec, "PyPTO Pro").strides or spec.alignment < 64:
                raise ContractError("PyPTO Pro requires packed 64-byte-aligned views")
    if prepared.native_abi != _native_abi(prepared.request):
        raise ContractError("unexpected PyPTO Pro physical argument order or representation")
    _validate_parameters(prepared)
    tensors, scalars = _slots(prepared)
    if len(tensors) > 32 or len(scalars) > 16:
        raise ContractError("PyPTO Pro HBG argument count exceeds runtime capacity")
    native_types = [
        f"__gm__ {p.type.dtype.to_c_type_string()}*"
        if isinstance(p.type, TensorSpec)
        else p.type.dtype.to_c_type_string()
        for p in prepared.contract.parameters
    ]
    lines = [
        "#include <type_traits>",
        '#include "host_build_graph/tensor.h"',
        '#include "native/pro.hpp"',
        f"using ProEntry = void({', '.join(native_types)});",
        f"static_assert(std::is_same_v<decltype(::{prepared.artifact.symbol}), ProEntry>, "
        '"Pro entry signature mismatch");',
        "__aicore__ inline void pro_invoke(__gm__ int64_t* args) {",
    ]
    arguments: list[str] = []
    for i, param in enumerate(prepared.contract.parameters):
        ctype = param.type.dtype.to_c_type_string()
        if i in tensors:
            lines.append(
                f"    const auto& t{i} = *reinterpret_cast<__gm__ simpler::hbg::Tensor*>(args[{tensors[i]}]);"
            )
            arguments.append(f"(reinterpret_cast<__gm__ {ctype}*>(t{i}.buffer.addr) + t{i}.start_offset)")
        else:
            lines += [
                f"    {ctype} a{i}{{}};",
                f"    uint64_t bits{i} = args[{len(tensors) + scalars[i]}];",
                f"    __builtin_memcpy(&a{i}, &bits{i}, sizeof(a{i}));",
            ]
            arguments.append(f"a{i}")
    lines += [f"    ::{prepared.artifact.symbol}({', '.join(arguments)});", "}", ""]
    files = tuple(_file(f"native/{f.path}", f.content) for f in prepared.artifact.files)
    adapter = SourceArtifact(
        (*files, _file("pro_call.hpp", "\n".join(lines).encode())),
        "pro_call.hpp",
        "pro_invoke",
        tuple(f"native/{p}" for p in prepared.artifact.include_dirs),
    )
    check = f"pypto_pro_check_{prepared_digest(prepared)}"
    return ExternalTask(
        callback_source(adapter),
        prepared,
        target,
        "hbg-pypto-pro-1",
        _preflight(prepared, check, view_pointer=True, non_overlapping=True),
        check,
        "a5-text-only",
    )
