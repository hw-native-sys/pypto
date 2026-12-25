# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Discover DSL support and target-specific parameter choices before compiling."""

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from inspect import isfunction
from types import FunctionType, MappingProxyType

import pypto.language as pl
from pypto.pypto_core import backend as _backend
from pypto.pypto_core import ir, passes

from .op import mx_ops, reg_ops, simt_ops, system_ops, tensor_ops, tile_ops, unified_ops


class ApiTier(Enum):
    """Whether the operation itself requires a backend feature."""

    PORTABLE = "portable"
    FEATURE_GATED = "feature_gated"


@dataclass(frozen=True)
class ApiContract:
    """DSL spelling, emitted IR operations, and the capabilities each option needs."""

    name: str
    tier: ApiTier
    ir_ops: tuple[str, ...]
    required_capabilities: tuple[str, ...]
    param_capabilities: Mapping[str, str]
    notes: str
    param_ir_ops: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: MappingProxyType({}))


_contracts: dict[str, ApiContract] = {}
_aliases: dict[str, str] = {}
_promoted_names: dict[FunctionType, str] = {}


def _register(
    name: str,
    *ops: str,
    requires: str = "",
    params: Mapping[str, str] | None = None,
    param_ops: Mapping[str, tuple[str, ...]] | None = None,
    gated: bool = False,
    notes: str = "",
    aliases: tuple[str, ...] = (),
) -> None:
    _contracts[name] = ApiContract(
        name,
        ApiTier.FEATURE_GATED if requires or gated else ApiTier.PORTABLE,
        ops,
        (requires,) if requires else (),
        MappingProxyType(dict(params or {})),
        notes,
        MappingProxyType(dict(param_ops or {})),
    )
    for alias in aliases:
        _aliases[alias] = name


def _register_mx() -> None:
    for name in mx_ops.__all__:
        ops = ()
        capability = "ir.mx_quant"
        if name in ("FP4E2M1X2", "FP4E1M2X2"):
            capability = "ir.packed_fp4"
        elif name == "quant_mx":
            ops = ("tensor.quant_mx", "tile.tquant_mx")
        elif name == "matmul_mx":
            ops = ("tensor.matmul_mx", "tile.matmul_mx")
        elif name.islower():
            ops = (f"tile.{name}",)
        aliases = (f"pl.{name}",)
        if name.startswith("FP4"):
            aliases += (f"pl.{name.lower()}",)
        _register(f"pl.mx.{name}", *ops, requires=capability, aliases=aliases)


def _register_async_communication() -> None:
    for name in (
        "tensor.put_async",
        "tensor.get_async",
        "system.set_session_config",
        "system.wait_event",
        "tensor.indexed_all_to_all_v",
    ):
        _register(f"pld.{name}", f"pld.{name}", requires="ascend.urma_async")

    # These APIs select their backend through the explicit session. A bare API
    # query means some engine is available; parameter queries select that engine.
    for name in (
        "tensor.get_async_event",
        "tensor.put_async_event",
        "system.make_session",
        "system.defer_wait_event",
    ):
        _register(
            f"pld.{name}",
            f"pld.{name}",
            gated=True,
            params={"RDMA": "ascend.rdma_async", "URMA": "ascend.urma_async"},
            notes="Explicit session engine: A3 RDMA (defer only) or A5 URMA.",
        )


def _register_contracts() -> None:
    matrix = {"tf32_mode": "ir.matmul_tf32", "fp8": "ir.matmul_fp8"}
    atomic = {"atomic_bf16": "ascend.atomic_add_bf16"}
    cache = {"extended_cache_policy": "ascend.extended_cache_policy"}
    for name in ("matmul", "matmul_acc", "matmul_bias", "gemv", "gemv_acc", "gemv_bias"):
        ops = (f"tile.{name}",)
        if name in ("matmul", "matmul_acc"):
            ops += (f"tensor.{name}",)
        _register(
            f"pl.{name}", *ops, params=matrix if name.startswith("matmul") else {"fp8": "ir.matmul_fp8"}
        )

    _register_mx()

    _register("pl.quant", "tensor.quant", "tile.quant", requires="ir.row_quant")
    scalar_cache = {"dcache_bypass": "ascend.scalar_dcache_bypass"}
    _register("pl.read", "tensor.read", "tile.read", params=scalar_cache, aliases=("pl.tensor.read",))
    _register("pl.write", "tensor.write", "tile.write", params=scalar_cache, aliases=("pl.tensor.write",))
    _register("pl.load", "tile.load", params=cache)
    _register("pld.tile.remote_load", "pld.tile.remote_load", params=cache, aliases=("pld.remote_load",))
    _register("pl.store", "tile.store", params=cache)
    _register("pl.set_cache_policy", params=cache)
    _register("pl.gather_row", "tile.gather_row", params={"MX_A_ND": "ir.mx_quant"})
    _register(
        "pl.gather", "tensor.gather", "tile.gather", "tile.gather_row", params={"MX_A_ND": "ir.mx_quant"}
    )
    _register(
        "pl.tpush_to_aiv",
        "tile.tpush_to_aiv",
        params={"dst": "ascend.direct_peer_push"},
        param_ops={"dst": ("tile.tpush_to_aiv_direct",)},
        aliases=("pl.system.tpush_to_aiv",),
    )
    _register("pl.tile.from_buffer", "tile.bind_reserved_mat", gated=True)
    _register("pl.tile.mark_remote_written", "tile.mark_remote_written", requires="ascend.direct_peer_push")
    for name in ("get_buf", "rls_buf"):
        _register(
            f"pl.system.{name}",
            f"system.{name}",
            requires="ascend.manual_buffer_token",
            aliases=(f"pl.{name}",),
        )
    for name in ("set_intra_block", "wait_intra_block"):
        _register(
            f"pl.system.{name}",
            f"system.{name}",
            params={
                "PIPE_S": "ascend.intra_block_pipe_s",
                "event_id_16_31": "ascend.extended_intra_block_event_ids",
            },
            aliases=(f"pl.{name}",),
        )

    for namespace, module in (("reg", reg_ops), ("simt", simt_ops)):
        cap = f"ir.{namespace}_scope"
        _register(f"pl.{namespace}_scope", requires=cap)
        for name, fn in vars(module).items():
            if name.startswith("_") or not isfunction(fn) or fn.__module__ != module.__name__:
                continue
            op = f"{namespace}.{name}"
            # SIMT launch is a statement, with no corresponding Call.
            _register(f"pl.{op}", *((op,) if op != "simt.launch" else ()), requires=cap)
    for name in ("Reg", "RegKind"):
        _register(f"pl.{name}", requires="ir.reg_scope")
    _register("pl.hardware_loop", requires="ir.hardware_loop")

    _register(
        "pld.tensor.allgather",
        "pld.tensor.allgather",
        params={"CCU_SCHED": "ascend.ccu_collective", "CCU_MS": "ascend.ccu_collective"},
    )
    for name in ("tensor.put", "tile.put", "tensor.remote_store", "tile.remote_store"):
        _register(f"pld.{name}", f"pld.{name}", params=atomic)
    _register_async_communication()

    _register("pl.tile.quant_mx_raw", "tile.tquant_mx_raw", requires="ir.mx_quant")
    _register("pl.system.set_task_cluster_pin", "system.set_task_cluster_pin", gated=True)
    _register("pl.system.set_task_cluster_lease", "system.set_task_cluster_lease", gated=True)
    _register("pl.tile.extract_into", "tile.extract_into", gated=True)
    _register(
        "pl.rem",
        "tile.rem",
        param_ops={"high_precision": ("tile.rem",)},
        notes="High precision uses the operation's scratch path where required.",
    )
    _register(
        "pl.rsqrt",
        "tile.rsqrt",
        "tensor.rsqrt",
        param_ops={"high_precision": ("tile.rsqrt",)},
        notes="High precision requires scratch for tile operands.",
    )
    for name in ("div", "log", "recip", "fmod"):
        _register(
            f"pl.{name}",
            f"tensor.{name}",
            f"tile.{name}",
            params={"high_precision": "ascend.high_precision_algorithm"},
            notes="Reports native high precision. Other targets warn and use default precision.",
        )

    # Ordinary unified operations follow their Tensor and Tile registry spellings.
    for name, fn in vars(unified_ops).items():
        if name.startswith("_") or not isfunction(fn) or fn.__module__ != unified_ops.__name__:
            continue
        key = f"pl.{name}"
        if key in _contracts or key in _aliases:
            continue
        ops = tuple(op for op in (f"tensor.{name}", f"tile.{name}") if ir.is_op_registered(op))
        if ops:
            _register(key, *ops)


def _register_promoted_ops() -> None:
    # Read the populated package dictionary directly. Resolving lazy DSL
    # attributes here would import the parser while initializing the dialect.
    modules = (("tile", tile_ops), ("tensor", tensor_ops), ("system", system_ops))
    for name in pl.__all__:
        fn = vars(pl).get(name)
        if not isfunction(fn):
            continue
        key = f"pl.{name}"
        spellings = [f"{ns}.{fn.__name__}" for ns, mod in modules if vars(mod).get(fn.__name__) is fn]
        if not spellings:
            continue
        if key not in _contracts and key not in _aliases:
            ops = tuple(op for op in spellings if ir.is_op_registered(op))
            if not ops:
                continue
            _register(key, *ops)
        _promoted_names[fn] = key
        for spelling in spellings:
            _aliases.setdefault(f"pl.{spelling}", _aliases.get(key, key))


_register_contracts()
_register_promoted_ops()


def get_contract(api_or_name: object) -> ApiContract:
    """Look up a public spelling or DSL callable. Unknown names raise KeyError."""
    if isinstance(api_or_name, str):
        key = api_or_name
    elif callable(api_or_name):
        name = getattr(api_or_name, "__name__", "")
        module = getattr(api_or_name, "__module__", "")
        leaf = module.rsplit(".", 1)[-1].removesuffix("_ops")
        if ".distributed." in module:
            key = f"pld.{leaf}.{name}"
        elif module in (reg_ops.__name__, simt_ops.__name__):
            key = f"pl.{leaf}.{name}"
        elif isfunction(api_or_name) and api_or_name in _promoted_names:
            key = _promoted_names[api_or_name]
        elif module.rsplit(".", 1)[-1].startswith("_tile_") and f"pl.tile.{name}" in _contracts:
            key = f"pl.tile.{name}"
        elif f"pl.{leaf}.{name}" in _contracts:
            key = f"pl.{leaf}.{name}"
        else:
            key = f"pl.{name}"
    else:
        key = ""
        for name in mx_ops.__all__:
            value = getattr(mx_ops, name)
            if isinstance(api_or_name, type(value)) and value == api_or_name:
                key = f"pl.mx.{name}"
                break
    if not key.startswith(("pl.", "pld.")):
        key = f"pl.{key}"
    return _contracts[_aliases.get(key, key)]


_Target = _backend.Backend | _backend.BackendType | None


def _resolve(backend: _Target) -> _backend.Backend:
    if backend is None:
        return _backend.get_backend()
    if isinstance(backend, _backend.BackendType):
        return _backend.get_backend_instance(backend)
    return backend


def is_supported(api_or_name: object, backend: _Target = None, *, param: str | None = None) -> bool:
    """Query an API or one of its named parameter choices on the selected target."""
    contract = get_contract(api_or_name)
    target = _resolve(backend)
    required = contract.required_capabilities
    ops = contract.ir_ops
    if param is not None:
        if param in contract.param_capabilities:
            required += (contract.param_capabilities[param],)
        elif param not in contract.param_ir_ops:
            raise KeyError(f"{contract.name} has no parameter choice {param!r}")
        ops += contract.param_ir_ops.get(param, ())
    return all(target.has_capability(cap) for cap in required) and all(
        target.check_op_support(op).supported for op in ops
    )


def supported_backends(api_or_name: object, *, param: str | None = None) -> tuple[_backend.Backend, ...]:
    """Return the built-in backend instances that implement this spelling."""
    return tuple(b for b in _backend.get_built_in_backends() if is_supported(api_or_name, b, param=param))


def list_apis(*, backend: _Target = None, tier: ApiTier | None = None) -> list[ApiContract]:
    """List contracts in name order, optionally filtering by target and tier."""
    return [
        c
        for _, c in sorted(_contracts.items())
        if (tier is None or tier == c.tier) and (backend is None or is_supported(c.name, backend))
    ]


def support_matrix() -> dict[str, dict[str, bool]]:
    """Map each canonical DSL spelling to support by backend type name."""
    targets = _backend.get_built_in_backends()
    return {c.name: {b.get_type_name(): is_supported(c.name, b) for b in targets} for c in list_apis()}


def check_program(program: ir.Program, backend: _Target = None) -> list[passes.Diagnostic]:
    """Inspect the actual parameters, types, scopes and operations in a program."""
    return passes.check_backend_support(program, backend)
