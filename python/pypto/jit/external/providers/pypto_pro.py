# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Discover PyPTO Pro kernels and snapshot device-callable v1 exports."""

import hashlib
import importlib
import sys
from typing import TYPE_CHECKING, Any

from pypto.pypto_core import DataType
from pypto.pypto_core.ir import TensorLayout

from ..contracts import (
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
    ScalarSpec,
    SourceArtifact,
    SourceFile,
    TensorEffect,
    TensorSpec,
    WritebackBinding,
)
from ..identity import _hash
from ..validation import ContractError, _immutable, validate_prepared, validate_request

if TYPE_CHECKING:
    from ..discovery import JITDeclaration

ABI_NAME = "pypto_pro.device_callable"
_INTEROP_REQUIRED = "PyPTO Pro requires a version with pypto_pro.interop"
_DTYPES = {
    DataType.FP32,
    DataType.FP16,
    DataType.BF16,
    DataType.INT8,
    DataType.INT16,
    DataType.INT32,
    DataType.INT64,
    DataType.INDEX,
    DataType.UINT8,
    DataType.UINT16,
    DataType.UINT32,
    DataType.UINT64,
    DataType.BOOL,
}
_CORES = {
    ("aic",): (Core.AIC,),
    ("aiv",): (Core.AIV,),
    ("aic", "aiv"): (Core.AIC, Core.AIV),
}


def _file(path: str, content: bytes) -> SourceFile:
    return SourceFile(path, hashlib.sha256(content).hexdigest(), content)


def _validate_view(spec: TensorSpec, name: str) -> None:
    elements = 1
    strides: list[int] = []
    for dim in reversed(spec.shape):
        if type(dim) is not int or dim <= 0:
            raise ContractError(f"PyPTO Pro: {name!r} requires a positive static tensor shape")
        strides.append(elements)
        elements *= dim
    if elements * spec.dtype.get_byte() % 64:
        raise ContractError(f"PyPTO Pro: {name!r} must occupy whole 64-byte cache lines")
    if spec.layout != TensorLayout.ND or spec.strides != tuple(reversed(strides)):
        raise ContractError(f"PyPTO Pro: {name!r} requires packed ND strides")
    if spec.alignment < 64:
        raise ContractError(f"PyPTO Pro: {name!r} requires at least 64-byte alignment")


def _validate_inputs(request: KernelRequest) -> None:
    validate_request(request)
    if (request.target.architecture, request.target.compiler) != ("a5", "ccec"):
        raise ContractError("PyPTO Pro requires the a5/ccec target")
    if request.constants or request.options:
        raise ContractError("PyPTO Pro does not support constants or compiler options")
    for parameter in request.parameters:
        spec = parameter.type
        if spec.dtype not in _DTYPES:
            raise ContractError(f"PyPTO Pro: unsupported dtype {spec.dtype} for {parameter.name!r}")
        if isinstance(spec, TensorSpec):
            _validate_view(spec, parameter.name)
        elif spec.dtype in (DataType.FP16, DataType.BF16):
            raise ContractError(f"PyPTO Pro: unsupported half-width scalar {parameter.name!r}")


def _native_abi(request: KernelRequest) -> NativeABI:
    fields: list[ABIParameter] = []
    for i, parameter in enumerate(request.parameters):
        if isinstance(parameter.type, TensorSpec):
            fields.append(ABIParameter(i, ABIValue.VIEW_POINTER, 8, 8))
        else:
            width = parameter.type.dtype.get_byte()
            fields.append(ABIParameter(i, ABIValue.SCALAR, width, width))
    return NativeABI(ABI_NAME, 1, tuple(fields))


def _contract(export: Any, request: KernelRequest) -> KernelContract:
    if len(request.parameters) != len(export.parameters):
        raise ContractError("PyPTO Pro: exported parameter count differs from the request")
    effects: list[TensorEffect] = []
    writebacks: list[WritebackBinding] = []
    for i, (parameter, native) in enumerate(zip(request.parameters, export.parameters, strict=True)):
        spec = parameter.type
        if parameter.name != native.name:
            raise ContractError(f"PyPTO Pro: parameter {i} name mismatch, expected {parameter.name!r}")
        if spec.dtype.to_c_type_string() != native.dtype:
            raise ContractError(f"PyPTO Pro: parameter {i} dtype mismatch, got {native.dtype!r}")
        if isinstance(spec, ScalarSpec):
            if native.shape is not None or native.access != "scalar":
                raise ContractError(f"PyPTO Pro: parameter {i} must be a by-value scalar")
            continue
        _immutable(native.shape, f"PyPTO Pro: parameter {i} shape", tuple[int, ...])
        if native.shape != spec.shape:
            raise ContractError(f"PyPTO Pro: parameter {i} shape mismatch, expected {spec.shape}")
        if native.access not in ("read", "write", "read_write"):
            raise ContractError(f"PyPTO Pro: parameter {i} invalid tensor access {native.access!r}")
        access = Access(native.access)
        if access == Access.READ:
            effects.append(TensorEffect(i, access, Coverage.NONE))
        else:
            # Access alone cannot prove full-view coverage. UNKNOWN retains
            # incoming dependencies and preserves untouched bytes.
            effects.append(TensorEffect(i, access, Coverage.UNKNOWN))
            writebacks.append(WritebackBinding(i))
    return KernelContract(request.parameters, tuple(effects), writebacks=tuple(writebacks))


def _artifact(export: Any) -> SourceArtifact:
    if type(export.source) is not str or not export.source:
        raise ContractError("PyPTO Pro: expected nonempty device source text")
    if type(export.symbol) is not str or type(export.compiler_version) is not str:
        raise ContractError("PyPTO Pro: expected a string symbol and compiler version")
    files = [_file("pro.hpp", export.source.encode())]
    _immutable(export.headers, "PyPTO Pro: headers", tuple[tuple[str, bytes], ...])
    for name, content in export.headers:
        files.append(_file(f"include/{name}", content))
    return SourceArtifact(tuple(files), "pro.hpp", export.symbol, ("include",) if len(files) > 1 else ())


def _prepare_export(export: Any, request: KernelRequest) -> PreparedKernel:
    """Validate a direct export with the same checks as an automatically discovered kernel."""
    _validate_inputs(request)
    try:
        if type(export.abi_version) is not int or export.abi_version != 1:
            raise ContractError(f"PyPTO Pro: expected ABI version 1, got {export.abi_version!r}")
        if export.cores not in _CORES:
            raise ContractError(f"PyPTO Pro: unsupported cores {export.cores!r}")
        cores = _CORES[export.cores]
        artifact = _artifact(export)
        prepared = PreparedKernel(
            request,
            _contract(export, request),
            artifact,
            _native_abi(request),
            ExecutionRequirements(
                cores, 2 if len(cores) == 2 else int(Core.AIV in cores), Completion.ENTRY_RETURN
            ),
            # Exported bytes identify the task, but cannot identify all live Python inputs.
            PreparationIdentity("pypto_pro", export.compiler_version, "1", _hash(artifact.files), False),
        )
        validate_prepared(prepared)
        return prepared
    except ContractError:
        raise
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ContractError(f"PyPTO Pro: invalid device export: {error}") from error


class PyPTOProProvider:
    """Inspect already-loaded Pro kernels without importing the optional compiler on ordinary calls."""

    def discover(self, kernel: object) -> "JITDeclaration | None":
        if "pypto_pro" not in sys.modules:
            return None
        try:
            interop = importlib.import_module("pypto_pro.interop")
        except ModuleNotFoundError as error:
            if error.name != "pypto_pro.interop":
                raise
            module = type(kernel).__module__
            if module == "pypto_pro" or module.startswith("pypto_pro."):
                raise ContractError(_INTEROP_REQUIRED) from error
            return None
        signature = interop.inspect_kernel(kernel)
        if signature is None:
            return None
        from pypto.backend.pypto_pro_jit import PyPTOProBinding  # noqa: PLC0415

        from ..discovery import JITDeclaration  # noqa: PLC0415

        return JITDeclaration(signature, PyPTOProBinding(self, kernel))

    def prepare(self, kernel: object, request: KernelRequest) -> PreparedKernel:
        _validate_inputs(request)
        try:
            interop = importlib.import_module("pypto_pro.interop")
        except ModuleNotFoundError as error:
            if error.name not in ("pypto_pro", "pypto_pro.interop"):
                raise
            raise ContractError(_INTEROP_REQUIRED) from error
        shapes = {p.name: p.type.shape for p in request.parameters if isinstance(p.type, TensorSpec)}
        export = interop.export_device(kernel, shapes=shapes, arch="3510")
        return _prepare_export(export, request)
