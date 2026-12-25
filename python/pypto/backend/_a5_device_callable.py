# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Shared A5 single-block JIT constraints, publication and device callback."""

import math
from dataclasses import replace

from pypto.jit.external.compatibility import request_from_context
from pypto.jit.external.contracts import (
    CompileTarget,
    Core,
    KernelRequest,
    ParameterSpec,
    SourceArtifact,
    TensorSpec,
)
from pypto.jit.external.identity import prepared_digest
from pypto.jit.external.validation import ContractError
from pypto.jit.specializer import SpecializeContext

from .external_bridge import ExternalTask
from .tmr_bridge import _file, _slots, publish


def packed_nd_view(spec: TensorSpec, provider: str) -> TensorSpec:
    """Constrain a static view to packed strides and whole A5 cache lines."""
    if any(type(dim) is not int or dim <= 0 for dim in spec.shape):
        raise ContractError(f"{provider} JIT requires positive static tensor shapes")
    shape = tuple(int(dim) for dim in spec.shape)
    if math.prod(shape) * spec.dtype.get_byte() % 64:
        raise ContractError(f"{provider} JIT requires tensor views occupying whole 64-byte cache lines")
    strides = tuple(math.prod(shape[axis + 1 :]) for axis in range(len(shape)))
    return replace(spec, strides=strides, alignment=64)


def static_nd_request(context: SpecializeContext, provider: str) -> KernelRequest:
    """Specialize tensor views while leaving the offset for per-call validation."""
    request = request_from_context(context, CompileTarget("a5", "ccec", "consumer-selected"))
    parameters: list[ParameterSpec] = []
    for parameter in request.parameters:
        spec = parameter.type
        if isinstance(spec, TensorSpec):
            spec = packed_nd_view(spec, provider)
        parameters.append(replace(parameter, type=spec))
    return replace(request, parameters=tuple(parameters))


def dynamic_nd_request(context: SpecializeContext, provider: str) -> KernelRequest:
    """Keep static views packed and bind each dynamic view's outer strides independently."""
    request = request_from_context(context, CompileTarget("a5", "ccec", "consumer-selected"))
    # A stride sharing a symbol with any extent would constrain that extent to
    # be positive and equal to the stride, even across unrelated parameters.
    used_symbols = {
        dim
        for parameter in request.parameters
        if isinstance(parameter.type, TensorSpec)
        for dim in parameter.type.shape
        if isinstance(dim, str)
    }

    def stride_symbol(index: int, axis: int) -> str:
        name = f"stride_{index}_{axis}"
        while name in used_symbols:
            name += "_"
        used_symbols.add(name)
        return name

    parameters: list[ParameterSpec] = []
    for index, parameter in enumerate(request.parameters):
        spec = parameter.type
        if isinstance(spec, TensorSpec):
            if not spec.shape or not all(
                type(dim) is str or (type(dim) is int and dim > 0) for dim in spec.shape
            ):
                raise ContractError(
                    f"{provider} JIT requires positive static dimensions or symbols in a nonempty shape, "
                    f"got {spec.shape!r} for {parameter.name}"
                )
            if all(type(dim) is int for dim in spec.shape):
                spec = packed_nd_view(spec, provider)
            else:
                outer = tuple(stride_symbol(index, axis) for axis in range(len(spec.shape) - 1))
                spec = replace(spec, strides=(*outer, 1), alignment=64)
        parameters.append(replace(parameter, type=spec))
    return replace(request, parameters=tuple(parameters))


def task_identity(task: ExternalTask) -> tuple[str, ...]:
    """Key downstream reuse on the prepared content and the selected bridge."""
    return (
        prepared_digest(task.prepared),
        task.bridge_version,
        task.target.runtime,
        task.target.version,
        task.binary_policy,
    )


def _cache_line_checks(task: ExternalTask, provider: str) -> str:
    """Check the actual contiguous blocks and the spacing between them on every submit."""
    tensors, _ = _slots(task.prepared)
    if not tensors:
        return ""
    # The binding checker has already proved rank <= 5, aligned first pointers,
    # non-overlap and a representable byte span. Each contiguous product and
    # each non-singleton stride in bytes is bounded by that span.
    # Only the initial gap-free axes can form one block. After the first
    # gap, every step must independently preserve the block's alignment.
    checks = f"""
    const auto check_cache_lines = [](const auto& t, uint64_t itemsize) {{
        for (unsigned i = 0; i < t.ndims; ++i) {{
            if (t.shapes[i] == 0) return;
        }}
        unsigned axes[5];
        for (unsigned i = 0; i < t.ndims; ++i) {{
            unsigned j = i;
            while (j > 0 && t.strides[axes[j - 1]] > t.strides[i]) {{
                axes[j] = axes[j - 1];
                --j;
            }}
            axes[j] = i;
        }}
        uint64_t contig_elems = 1;
        bool in_contig = true;
        for (unsigned i = 0; i < t.ndims; ++i) {{
            const unsigned axis = axes[i];
            if (t.shapes[axis] <= 1) continue;
            if (in_contig && t.strides[axis] == contig_elems) {{
                contig_elems *= t.shapes[axis];
            }} else {{
                in_contig = false;
                always_assert((uint64_t(t.strides[axis]) * itemsize) % 64 == 0 &&
                              "{provider}: strided view outer stride must be a multiple of 64 bytes");
            }}
        }}
        always_assert((contig_elems * itemsize) % 64 == 0 &&
                      "{provider}: tensor view must occupy whole 64-byte cache lines");
    }};"""
    for index, slot in tensors.items():
        spec = task.prepared.contract.parameters[index].type
        checks += f"\n    check_cache_lines(args.tensor({slot}).ref(), {spec.dtype.get_byte()});"
    return checks


def attach_single_block(
    context: SpecializeContext,
    task: ExternalTask,
    output_dir: str,
    provider: str,
    *,
    check_cache_lines: bool = False,
) -> None:
    """Publish the validated source and enforce launch constraints at every submit."""
    prepared = task.prepared
    # Lazy binary loading outlives this preparation call.
    native = publish(task, output_dir)
    entry = native.source
    execution = prepared.execution
    context.external_core_type = "mixed" if len(execution.cores) == 2 else execution.cores[0].value
    context.external_aic_source = entry if Core.AIC in execution.cores else None
    context.external_aiv_source = entry if Core.AIV in execution.cores else None
    context.external_dual_aiv_dispatch = execution.aiv_lanes == 2
    context.external_include_dirs = native.include_dirs
    context.external_contract = prepared.contract
    context.external_runtime = (
        "host_build_graph" if task.target.runtime == "host_build_graph" else "tensormap_and_ringbuffer"
    )
    symbol = f"{task.preflight_symbol}_jit"
    context.external_preflight_source = (
        task.preflight_source.removeprefix("#pragma once\n")
        + f"""
inline void {symbol}(const CoreTaskArgs& args) {{
    always_assert(args.launch_spec.block_num() == 1 && "{provider}: one block required");
    always_assert(!args.launch_spec.require_sync_start() && "{provider}: no sync start");
    {task.preflight_symbol}(args);{_cache_line_checks(task, provider) if check_cache_lines else ""}
}}
"""
    )
    context.external_preflight_symbol = symbol
    context.external_binary_policy = task.binary_policy


def callback_source(adapter: SourceArtifact) -> SourceArtifact:
    """Drain work and restore device state around a synchronous A5 callback."""
    lines = [
        '#include "c_api/asc_simd.h"',
        f'#include "{adapter.entry}"',
        'extern "C" __aicore__ void kernel_entry(__gm__ int64_t* args) {',
        # The runtime's scalar executor does not use UB/L1/L0 or sync events
        # while the callback runs. Drain inherited work before acquiring them.
        "    pipe_barrier(PIPE_ALL);",
        "    asc_dcci_entire_out();",
        "    dsb(DSB_DDR);",
        "    set_atomic_none();",
        "    uint64_t saved_ctrl = asc_get_ctrl();",
        "#if defined(__DAV_CUBE__)",
        "    asc_set_ctrl(saved_ctrl & ~(1ULL << 46)); // Clear inherited HF32 on AIC.",
        "#endif",
        f"    {adapter.symbol}(args);",
        # Return is the executor's permission to publish task completion and run
        # the next callback. No async operations or writes may outlive this point.
        "    pipe_barrier(PIPE_ALL);",
        "    asc_dcci_entire_out();",
        "    dsb(DSB_DDR);",
        # Re-establish the same public ASC defaults used at export entry. The
        # following task must not inherit DMA/padding/mask configuration.
        "    asc_init();",
        "    asc_set_gm2l1_loop_size(1, 1);",
        "    asc_set_gm2ub_loop_size(1, 1);",
        "    asc_set_ub2gm_loop_size(1, 1);",
        "    asc_set_l0c2gm_config(0, 0, false);",
        "    asc_set_l0c2gm_nz2nd(0, 0, 0);",
        "    asc_set_l0c_copy_prequant(0);",
        "    asc_set_l0c2gm_quant_post(0);",
        "    asc_set_l0c2gm_relu_alpha(0);",
        "    float lrelu_alpha = 0.0f;",
        "    asc_set_l0c2gm_lrelu_alpha(lrelu_alpha);",
        "    asc_set_l0c2gm_channel_para(0);",
        "    asc_set_copy_pad_val(static_cast<uint32_t>(0));",
        "    asc_set_ndim_pad_value(static_cast<uint32_t>(0));",
        "    asc_set_gm2l1_pad(static_cast<uint32_t>(0));",
        "    asc_set_l13d_padding(static_cast<uint64_t>(0));",
        "    asc_set_l12l0_padding_val(static_cast<uint64_t>(0));",
        "    set_atomic_none();",
        "    asc_set_ctrl(saved_ctrl);",
        "}",
        "",
    ]
    return SourceArtifact(
        (*adapter.files, _file("bridge.cpp", "\n".join(lines).encode())),
        "bridge.cpp",
        "kernel_entry",
        adapter.include_dirs,
    )
