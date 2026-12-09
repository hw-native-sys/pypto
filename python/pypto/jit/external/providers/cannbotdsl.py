# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Prepare owned CANNBotDSL exports through its public device-callable API.

This is the direct provider protocol, not a capturing registry implementation.
Every request passes live Python inputs to export_device, which can reuse a verified trace.
The named descriptor ABI deliberately requires a dedicated runtime bridge;
it must never be relabeled as c_pointer or executed without manifest checks.
"""

import ast
import hashlib
import importlib
import inspect
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, cast, get_args, get_origin

if TYPE_CHECKING:
    from ..discovery import JITDeclaration

from pypto._cache_config import record_stats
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
from ..validation import ContractError, validate_prepared, validate_request

ABI_NAME = "cannbotdsl.device_callable"
# Names and element tags belong to the public DSL API/export protocol. Keep
# INDEX distinct in the request even though its physical representation is i64.
_DTYPES = {
    DataType.FP16: ("float16", "f16"),
    DataType.BF16: ("bfloat16", "bf16"),
    DataType.FP32: ("float32", "f32"),
    DataType.FP8E4M3FN: ("float8_e4m3fn", "f8e4m3"),
    DataType.FP8E5M2: ("float8_e5m2", "f8e5m2"),
    DataType.FP8E8M0: ("float8_e8m0", "f8e8m0"),
    DataType.INT8: ("int8", "i8"),
    DataType.INT16: ("int16", "i16"),
    DataType.INT32: ("int32", "i32"),
    DataType.INT64: ("int64", "i64"),
    DataType.INDEX: ("int64", "i64"),
    DataType.UINT8: ("uint8", "u8"),
    DataType.UINT16: ("uint16", "u16"),
    DataType.UINT32: ("uint32", "u32"),
    DataType.UINT64: ("uint64", "u64"),
    DataType.BOOL: ("bool", "bool"),
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(f"CANNBotDSL: {message}")


def _is_constexpr(annotation: Any, marker: object) -> bool:
    if get_origin(annotation) is Annotated:
        annotation = get_args(annotation)[0]
    if isinstance(annotation, str):
        # inspect_kernel may expose a postponed annotation without its defining
        # namespace. Read the marker spelling without evaluating DSL source.
        try:
            node = ast.parse(annotation, mode="eval").body
        except SyntaxError:
            return False
        return isinstance(node, ast.Subscript) and (
            isinstance(node.value, ast.Name)
            and node.value.id == "Constexpr"
            or isinstance(node.value, ast.Attribute)
            and node.value.attr == "Constexpr"
        )
    return get_origin(annotation) is marker


def _arguments(cb: Any, kernel: object, request: KernelRequest) -> list[Any]:
    info = cb.inspect_kernel(kernel)
    _require(info is not None, "expected a kernel recognized by inspect_kernel()")
    _require(not info.configured, "expected an unconfigured kernel without host launch dimensions")
    parameters = tuple(info.signature.parameters.values())
    _require(
        all(
            p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            and p.default is inspect.Parameter.empty
            for p in parameters
        ),
        "preparation requires explicit positional parameters without defaults",
    )
    constants = dict(request.constants)
    names = [p.name for p in request.parameters]
    _require(not set(names) & constants.keys(), "runtime and constexpr parameter names overlap")
    _require(
        [p.name for p in parameters if p.name not in constants] == names
        and constants.keys() <= info.signature.parameters.keys(),
        "request parameter names/order do not match the kernel signature",
    )
    values: dict[str, Any] = dict(constants)
    symbols: dict[str, Any] = {}
    stride_symbols = {
        stride
        for parameter in request.parameters
        if isinstance(parameter.type, TensorSpec)
        for stride in parameter.type.strides
        if isinstance(stride, str)
    }

    def dimension(value: int | str) -> Any:
        if isinstance(value, int):
            return value
        if value not in symbols:
            # Extent-only symbols admit empty views. A symbol used anywhere as
            # a stride must be positive, including when shared with an extent.
            symbols[value] = cb.Dim(value, min=1 if value in stride_symbols else 0)
        return symbols[value]

    for p in request.parameters:
        spec = p.type
        name, _ = _DTYPES[spec.dtype]
        dtype = getattr(cb.dtypes, name, None)
        _require(dtype is not None, f"installed compiler does not support dtype {spec.dtype}")
        if isinstance(spec, ScalarSpec):
            values[p.name] = dtype
        else:
            values[p.name] = cb.TensorSpec(
                tuple(dimension(d) for d in spec.shape),
                dtype,
                stride=tuple(dimension(d) for d in spec.strides),
            )
    return [values[p.name] for p in parameters]


def _validate_inputs(request: KernelRequest) -> None:
    validate_request(request)
    _require(
        (request.target.architecture, request.target.compiler) == ("a5", "ccec"),
        "device export requires the a5/ccec target",
    )
    _require(not request.options, "compiler options are not yet supported by this adapter")
    for p in request.parameters:
        spec = p.type
        _require(spec.dtype in _DTYPES, f"unsupported dtype {spec.dtype} for parameter {p.name!r}")
        if isinstance(spec, TensorSpec):
            _require(spec.layout == TensorLayout.ND, f"parameter {p.name!r} requires ND layout")
            # Do not infer contiguity from shape. The public exporter requires a
            # unit inner stride; callers must express it as an actual constraint.
            _require(
                bool(spec.shape) and bool(spec.strides) and spec.strides[-1] == 1,
                f"parameter {p.name!r} requires explicit strides with innermost stride 1",
            )
            _require(0 not in spec.strides, f"parameter {p.name!r} requires positive strides")


def _file(path: str, content: bytes) -> SourceFile:
    return SourceFile(path, hashlib.sha256(content).hexdigest(), content)


def _expect_metadata(actual: Any, expected: Any, label: str) -> None:
    # JSON comparison is type-sensitive: Python equality would accept True as
    # offset 1 and 8.0 as an ABI size. Field order in objects is immaterial.
    _require(
        json.dumps(actual, sort_keys=True, allow_nan=False)
        == json.dumps(expected, sort_keys=True, allow_nan=False),
        f"{label}: expected {expected!r}, got {actual!r}",
    )


def _expect_records(actual: Any, expected: list[dict[str, Any]], label: str) -> None:
    _require(isinstance(actual, list), f"{label} must be an array")
    # Retain duplicates and JSON types while ignoring only the record order.
    _expect_metadata(
        sorted(json.dumps(record, sort_keys=True, allow_nan=False) for record in actual),
        sorted(json.dumps(record, sort_keys=True, allow_nan=False) for record in expected),
        label,
    )


def _validate_descriptor(item: dict[str, Any], spec: TensorSpec) -> None:
    """Check the v1 POD layout independently of the source's static assertions.

    The pointer precedes packed int64 dynamic shape fields, then packed int64
    dynamic stride fields. Slots are local to each array; offsets are bytes
    from the descriptor base. Static dimensions have no physical field.
    """
    fields: list[dict[str, Any]] = []
    for field, dimensions in (("shape", spec.shape), ("stride", spec.strides)):
        slot = 0
        for axis, dimension in enumerate(dimensions):
            if isinstance(dimension, str):
                fields.append(
                    {"field": field, "dimension": axis, "slot": slot, "offset": 8 * (len(fields) + 1)}
                )
                slot += 1
    label = f"parameter {item['logical_index']} descriptor"
    _expect_metadata(item["pointer_offset"], 0, f"{label} pointer offset")
    _expect_metadata(item["alignment"], 8, f"{label} alignment")
    _expect_metadata(item["size"], 8 * (1 + len(fields)), f"{label} size")
    # The record sequence is not the ABI order: byte offsets are. Compare the
    # complete records without sorting untrusted offset values or coercing them.
    _expect_records(item["dynamic_fields"], fields, f"{label} dynamic fields")


def _validate_logical_contract(manifest: dict[str, Any], request: KernelRequest) -> None:
    contract = manifest["contract"]
    _expect_metadata(contract["schema_version"], 6, "logical contract schema")
    logical = [p for p in contract["parameters"] if p["role"] == "runtime"]
    stride_symbols = {
        value
        for p in request.parameters
        if isinstance(p.type, TensorSpec)
        for value in p.type.strides
        if isinstance(value, str)
    }
    symbols: set[str] = set()

    def expression(value: int | str) -> dict[str, Any]:
        if isinstance(value, int):
            return {"kind": "constant", "value": value}
        symbols.add(value)
        return {"kind": "dimension", "name": value}

    for parameter, declared in zip(request.parameters, logical):
        spec = parameter.type
        if not isinstance(spec, TensorSpec):
            continue
        # Physical -1 markers erase symbol identities. Check the logical
        # expressions too, or a renamed/shared dimension can change semantics
        # while producing an identical native descriptor layout.
        _expect_metadata(
            declared["argument"],
            {
                "kind": "tensor",
                "element": _DTYPES[spec.dtype][1],
                "address_space": "GM",
                "shape": [expression(d) for d in spec.shape],
                "stride": [expression(d) for d in spec.strides],
            },
            f"parameter {parameter.name!r} logical tensor contract",
        )
    expected = [
        {"name": name, "min": int(name in stride_symbols), "max": None, "multiple_of": 1} for name in symbols
    ]
    _expect_records(contract["dimensions"], expected, "logical dimension constraints")
    _expect_metadata(
        contract["tensor_views"],
        {
            "layout": "ND",
            "pointer": "first_valid_element",
            "offset_applied_by": "consumer",
            "positive_strides": True,
            "innermost_stride": 1,
            "non_overlapping": True,
            "validation": "consumer_must_prove_or_check_shapes_strides_and_dimension_relations",
        },
        "tensor view convention",
    )
    _expect_metadata(
        contract["aliasing"],
        {"single_parameter_inplace": True, "readonly_overlap": True, "cross_parameter_write_overlap": False},
        "tensor aliasing convention",
    )


def _artifact(cb: Any, source: object, manifest: dict[str, Any]) -> SourceArtifact:
    if not isinstance(source, str):
        raise ContractError("CANNBotDSL: device source must be text")
    # 0.8.5 attaches diagnostic locations to a str subclass. Own only the UTF-8
    # source covered by the manifest digest, independent of those locations.
    payload = str.encode(source, "utf-8")
    _require(bool(payload), "device export returned empty source")
    _require(hashlib.sha256(payload).hexdigest() == manifest["source_sha256"], "source digest mismatch")
    # Preserve all provider-specific requirements for the named ABI's runtime
    # bridge: POD fields, views, state, resources, completion and binary loading.
    # Copying the JSON prevents subsequent mutations of DeviceExport.manifest.
    files = [
        _file("device_callable.hpp", payload),
        _file("device_manifest.json", json.dumps(manifest, sort_keys=True, allow_nan=False).encode()),
    ]
    root = Path(cb.get_include()).resolve()
    for name, digest in sorted(manifest["build_requirements"]["dsl_headers"].items()):
        relative = Path(name)
        _require(
            bool(name) and not relative.is_absolute() and ".." not in relative.parts,
            f"invalid DSL header path {name!r}",
        )
        path = (root / relative).resolve()
        _require(path.is_relative_to(root), f"DSL header escapes include directory: {name!r}")
        try:
            content = path.read_bytes()
        except OSError as error:
            raise ContractError(f"CANNBotDSL: cannot read declared DSL header {name!r}: {error}") from error
        _require(hashlib.sha256(content).hexdigest() == digest, f"DSL header digest mismatch: {name!r}")
        files.append(_file(f"include/{name}", content))
    return SourceArtifact(tuple(files), "device_callable.hpp", manifest["symbol"], ("include",))


def _contracts(
    manifest: Any, request: KernelRequest
) -> tuple[KernelContract, NativeABI, ExecutionRequirements]:
    """Decode the same contract at preparation and owned-artifact consumption."""
    _require(isinstance(manifest, dict), "device manifest must be an object")
    _require(
        manifest.get("protocol") == ABI_NAME
        and type(manifest.get("schema_version")) is int
        and manifest["schema_version"] == 1,
        "expected device_callable export protocol version 1",
    )
    _require(manifest["arch"] == "dav-3510", "export architecture differs from a5")
    _require(manifest["calling_convention"] == "device_function", "expected a device function")
    for section in (
        "contract",
        "resources",
        "state",
        "loading",
        "build_requirements",
        "completion",
        "producer",
        "participants",
    ):
        _require(isinstance(manifest.get(section), dict), f"missing or invalid {section} metadata")
    logical = [p for p in manifest["contract"]["parameters"] if p["role"] == "runtime"]
    _require(
        [p["name"] for p in logical] == [p.name for p in request.parameters],
        "runtime contract parameter names/order differ from the request",
    )
    physical = manifest["parameters"]
    indices = [p["logical_index"] for p in physical]
    _require(
        all(type(i) is int for i in indices) and sorted(indices) == list(range(len(request.parameters))),
        "native ABI must represent every logical parameter exactly once",
    )
    abi: list[ABIParameter] = []
    effects: dict[int, TensorEffect] = {}
    for item in physical:
        index = item["logical_index"]
        parameter = request.parameters[cast(int, index)]
        _require(item["name"] == parameter.name, f"native parameter {index} has a different name")
        tensor = isinstance(parameter.type, TensorSpec)
        _require(item["kind"] == ("tensor" if tensor else "scalar"), f"parameter {index} kind mismatch")
        abi.append(
            ABIParameter(
                index, ABIValue.DESCRIPTOR if tensor else ABIValue.SCALAR, item["size"], item["alignment"]
            )
        )
        if isinstance(parameter.type, TensorSpec):
            spec = parameter.type
            _require(item["dtype"] == _DTYPES[spec.dtype][1], f"parameter {index} dtype mismatch")
            _require(
                type(item["layout_map"]) is int and item["layout_map"] == 0,
                f"parameter {index} requires an ND descriptor",
            )
            for field, dimensions in (("shape", spec.shape), ("stride", spec.strides)):
                # The export protocol encodes dynamic extents/strides as -1;
                # their equality relationships remain in the retained contract.
                expected_dimensions = [d if isinstance(d, int) else -1 for d in dimensions]
                _require(
                    item[field] == expected_dimensions and all(type(d) is int for d in item[field]),
                    f"parameter {index} {field} differs from the request",
                )
            _validate_descriptor(item, spec)
            access = Access(item["access"])
            coverage = Coverage.UNKNOWN if access in (Access.WRITE, Access.READ_WRITE) else Coverage.NONE
            # An access mask proves a write exists, never that every element of
            # the argument is overwritten. Retain incoming dependencies.
            effects[index] = TensorEffect(index, access, coverage)
        else:
            # Scalar element tags live in the logical contract, not the native
            # slot. Equal byte widths do not imply compatible scalar types.
            argument = logical[index]["argument"]
            _require(argument["kind"] == "scalar", f"parameter {index} scalar contract kind mismatch")
            expected_element = _DTYPES[parameter.type.dtype][1]
            _require(
                argument["element"] == expected_element,
                f"parameter {index} scalar dtype mismatch: expected {expected_element}, "
                f"got {argument['element']!r}",
            )
            dtype = parameter.type.dtype
            size = dtype.get_byte()
            # Integer SSA carriers can be signed even for unsigned logical
            # values. Validate kind/width here; a bridge must preserve the bits
            # rather than infer a numeric conversion from the C++ spelling.
            kind = "bool" if dtype == DataType.BOOL else "float" if expected_element[0] in "fb" else "integer"
            for field, expected in (
                ("size", size),
                ("alignment", size),
                ("bits", 1 if dtype == DataType.BOOL else size * 8),
                ("scalar_kind", kind),
            ):
                _expect_metadata(item[field], expected, f"parameter {index} scalar {field}")
    _validate_logical_contract(manifest, request)
    cores = {"aic": (Core.AIC,), "aiv": (Core.AIV,), "mixed": (Core.AIC, Core.AIV)}
    core_type = manifest["core_type"]
    _require(core_type in cores, f"unsupported core type {core_type!r}")
    expected = {"aic": int(core_type != "aiv"), "aiv": 2 if core_type == "mixed" else int(core_type == "aiv")}
    _require(
        manifest["participants"] == expected
        and all(type(value) is int for value in manifest["participants"].values()),
        "unexpected AIC/AIV participant topology",
    )
    completion = manifest["completion"]
    _require(
        all(
            completion.get(key) is True
            for key in ("local_pipelines_drained", "scalar_gm_flushed", "ddr_barrier")
        )
        and completion.get("publication") == "consumer_after_all_participants_return",
        "export does not guarantee local completion before participant return",
    )
    return (
        KernelContract(
            request.parameters,
            tuple(effects[i] for i in sorted(effects)),
            writebacks=tuple(
                WritebackBinding(i) for i in sorted(effects) if effects[i].coverage != Coverage.NONE
            ),
        ),
        NativeABI(ABI_NAME, 1, tuple(abi)),
        ExecutionRequirements(cores[core_type], expected["aiv"], Completion.ENTRY_RETURN),
    )


def _prepare_export(cb: Any, export: Any, request: KernelRequest) -> PreparedKernel:
    manifest = export.manifest
    contract, abi, execution = _contracts(manifest, request)
    artifact = _artifact(cb, export.source, manifest)
    prepared = PreparedKernel(
        request,
        contract,
        artifact,
        abi,
        execution,
        # The output digest is useful provenance but cannot prove a complete
        # Python input snapshot. Never authorize preparation-cache reuse with it.
        PreparationIdentity(
            "cannbotdsl",
            manifest["producer"]["version"],
            "1",
            hashlib.sha256(artifact.files[0].content + artifact.files[1].content).hexdigest(),
            False,
        ),
    )
    validate_prepared(prepared)
    return prepared


class CANNBotDSLProvider:
    """Direct device export and automatic ordinary JIT discovery.

    TMRBridge.lower supports the checked single-block A5 AIC/AIV/MIX subset.
    Call the native kernel directly in ordinary JIT, or use
    cannbotdsl_runtime.compile_task and build_submitter for direct execution.
    Both consume the manifest and require binary admission and completion-based
    ordering. Other resource or launch requirements are rejected.
    """

    def discover(self, kernel: object) -> "JITDeclaration | None":
        """Recognize native objects through the already-loaded public DSL API."""
        cb: Any = sys.modules.get("cannbotdsl")
        inspect_kernel = getattr(cb, "inspect_kernel", None)
        if not callable(inspect_kernel):
            return None
        info = cast(Any, inspect_kernel(kernel))
        if info is None:
            return None
        _require(not info.configured, "expected an unconfigured kernel without host launch dimensions")
        from pypto.backend.cannbotdsl_jit import CANNBotDSLBinding  # noqa: PLC0415

        from ..discovery import JITDeclaration  # noqa: PLC0415

        signature: inspect.Signature = info.signature
        marker = getattr(cb, "Constexpr", inspect.Parameter.empty)
        constexpr_params = frozenset(
            p.name for p in signature.parameters.values() if _is_constexpr(p.annotation, marker)
        )
        return JITDeclaration(signature, CANNBotDSLBinding(self, kernel), constexpr_params)

    def prepare(self, kernel: object, request: KernelRequest) -> PreparedKernel:
        _validate_inputs(request)
        try:
            cb = importlib.import_module("cannbotdsl")
        except ModuleNotFoundError as error:
            if error.name != "cannbotdsl":
                raise
            raise ContractError(
                "CANNBotDSL: install cannbot-dsl with the public export_device API"
            ) from error
        _require(
            all(
                callable(getattr(cb, name, None))
                for name in ("export_device", "inspect_kernel", "get_include")
            ),
            "installed package needs export_device(), inspect_kernel() and get_include()",
        )
        arguments = _arguments(cb, kernel, request)
        info = getattr(cb, "device_export_cache_info", None)
        before = cast(Any, info()) if callable(info) else None
        export = cb.export_device(kernel, *arguments, arch="dav-3510")
        after = cast(Any, info()) if callable(info) else None
        if before is not None and after is not None and after.hits > before.hits:
            record_stats(preparation_requests=1, preparation_hits=1)
        else:
            bypassed = before is None or after is None or after.bypasses > before.bypasses
            record_stats(preparation_requests=1, preparation_builds=1, preparation_bypasses=int(bypassed))
        try:
            return _prepare_export(cb, export, request)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            if isinstance(error, ContractError):
                raise
            raise ContractError(f"CANNBotDSL: invalid device export: {error}") from error
