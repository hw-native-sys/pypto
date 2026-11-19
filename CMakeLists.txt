# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.15)

# Support both scikit-build and native CMake builds
if(DEFINED SKBUILD_PROJECT_NAME)
    # Building with scikit-build-core
    project(${SKBUILD_PROJECT_NAME} VERSION ${SKBUILD_PROJECT_VERSION})
    set(SKBUILD_MODE ON)
else()
    # Building with native CMake
    file(STRINGS "${CMAKE_SOURCE_DIR}/pyproject.toml" _version_line LIMIT_COUNT 1 REGEX "^version ?= ?\"")

    if(_version_line)
        string(REGEX REPLACE "^version ?= ?\"([^\"]*)\".*" "\\1" _pypto_version "${_version_line}")
        project(pypto VERSION ${_pypto_version})
    else()
        message(FATAL_ERROR "Failed to parse version from pyproject.toml")
    endif()

    set(SKBUILD_MODE OFF)
endif()

set(LIBRARY_NAME "${PROJECT_NAME}_core")

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# Enable ccache if available
find_program(CCACHE_PROGRAM ccache)

if(CCACHE_PROGRAM)
    message(STATUS "Found ccache: ${CCACHE_PROGRAM}")
    set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
    set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
else()
    message(STATUS "ccache not found")
endif()

# Set default build type if not specified
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE "RelWithDebInfo" CACHE STRING "Build type (Debug or Release)" FORCE)
endif()

# Compiler flags
set(CMAKE_CXX_FLAGS_DEBUG "-g -O0")
set(CMAKE_CXX_FLAGS_RELEASE "-O2 -DNDEBUG")

# RelWithDebInfo's debug level is a knob rather than a literal, because its two
# consumers want different things from it. Level 2 is what a developer needs
# under a debugger: locals and types. Level 1 keeps function descriptions and
# the line-number tables -- everything libbacktrace reads to turn a PC into the
# `File "src/...", line N` frames tests/ut/core/test_error.py pins -- and drops
# the rest.
#
# Measured on this tree with gcc 15.2, the compiler CI builds with: the
# extension goes 304 MiB -> 62.5 MiB and the wheel around it 111 MiB -> 18 MiB,
# the compile is about a third faster, and the backtraces come out
# byte-identical. .debug_line survives at 6.2 MiB; .debug_loclists (variable
# locations) goes to zero and .debug_info drops 206 MiB -> 22 MiB.
#
# The default stays 2, so a local build is exactly what it was. CI passes 1: it
# never attaches a debugger to what it builds, and it pays for the difference
# once per build and eight more times per run in wheel installs.
set(PYPTO_DEBUG_INFO_LEVEL "2" CACHE STRING
    "Debug info level for RelWithDebInfo builds: 2 = full, 1 = backtraces only")
set_property(CACHE PYPTO_DEBUG_INFO_LEVEL PROPERTY STRINGS 0 1 2 3)
if(NOT PYPTO_DEBUG_INFO_LEVEL MATCHES "^[0-3]$")
    message(FATAL_ERROR
        "PYPTO_DEBUG_INFO_LEVEL must be a gcc/clang debug level 0-3, got "
        "'${PYPTO_DEBUG_INFO_LEVEL}'")
endif()
set(CMAKE_CXX_FLAGS_RELWITHDEBINFO "-g${PYPTO_DEBUG_INFO_LEVEL} -O2 -DNDEBUG")

# Fix debug info paths when building in a temp directory (e.g., pip install)
# This remaps paths in DWARF debug info so backtraces show clean relative paths
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang|GNU")
    # Remap source directory to "." so absolute source paths become relative
    add_compile_options(-fdebug-prefix-map=${CMAKE_SOURCE_DIR}=.)
endif()

option(PYPTO_BUILD_PYTHON_BINDINGS "Build the PyPTO Python extension" ON)
if(PYPTO_BUILD_PYTHON_BINDINGS)
    find_package(Python COMPONENTS Interpreter Development REQUIRED)
    find_package(nanobind CONFIG REQUIRED)
elseif(SKBUILD_MODE)
    message(FATAL_ERROR "Building a PyPTO wheel requires PYPTO_BUILD_PYTHON_BINDINGS=ON")
endif()

# Include directories
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_SOURCE_DIR})

# External dependencies
include(${CMAKE_SOURCE_DIR}/cmake/libbacktrace.cmake)
include(${CMAKE_SOURCE_DIR}/cmake/msgpack.cmake)

# PyPTO core sources
set(PYPTO_SOURCES
    # Core
    src/core/backtrace.cpp
    src/core/error.cpp

    # IR - Core
    src/ir/transforms/utils/hardware_loop_analysis.cpp
    src/ir/builder.cpp
    src/ir/core.cpp
    src/ir/expr.cpp
    src/ir/function.cpp
    src/ir/memref.cpp
    src/ir/op_registry.cpp
    src/ir/program.cpp
    src/ir/simt_analysis.cpp
    src/ir/control_flow_body.cpp
    src/ir/stmt.cpp
    src/ir/type.cpp

    # IR - Operators
    src/ir/op/simt_ops.cpp
    src/ir/op/simt_math_ops.cpp
    src/ir/op/buffer_ops/conversion.cpp
    src/ir/op/buffer_ops/indexed.cpp
    src/ir/op/buffer_ops/elementwise.cpp
    src/ir/op/buffer_ops/matrix.cpp
    src/ir/op/buffer_ops/memory.cpp
    src/ir/op/buffer_ops/axis.cpp
    src/ir/op/buffer_ops/transpose.cpp
    src/ir/op/buffer_ops/view.cpp
    src/ir/op/reg_ops/reg_ops.cpp
    src/ir/op/tile_ops/batch_matmul.cpp
    src/ir/op/tile_ops/broadcast.cpp
    src/ir/op/tile_ops/dequant.cpp
    src/ir/op/tile_ops/elementwise.cpp
    src/ir/op/tile_ops/matmul.cpp
    src/ir/op/tile_ops/matmul_mx.cpp
    src/ir/op/tile_ops/memory.cpp
    src/ir/op/tile_ops/quant.cpp
    src/ir/op/tile_ops/quant_mx.cpp
    src/ir/op/tile_ops/reduction.cpp
    src/ir/op/tile_ops/transform.cpp
    src/ir/op/tile_ops/unary.cpp
    src/ir/op/tile_ops/cross_core.cpp
    src/ir/op/tile_ops/sort.cpp
    src/ir/op/tile_ops/gather.cpp
    src/ir/op/tile_ops/paged_gather.cpp
    src/ir/op/tile_ops/scatter.cpp
    src/ir/op/sync_ops/sync.cpp
    src/ir/op/sync_ops/cross_core.cpp
    src/ir/op/sync_ops/task.cpp
    src/ir/op/sync_ops/launch.cpp
    src/ir/op/distributed/memory.cpp
    src/ir/op/distributed/world_size.cpp
    src/ir/op/distributed/num_workers.cpp
    src/ir/op/distributed/remote_load.cpp
    src/ir/op/distributed/remote_store.cpp
    src/ir/op/distributed/collective.cpp
    src/ir/op/distributed/get.cpp
    src/ir/op/distributed/put.cpp
    src/ir/op/distributed/get_async.cpp
    src/ir/op/distributed/put_async.cpp
    src/ir/op/distributed/async_session.cpp
    src/ir/op/distributed/get_comm_ctx.cpp
    src/ir/op/distributed/system.cpp
    src/ir/op/distributed/allreduce.cpp
    src/ir/op/distributed/intrinsics.cpp
    src/ir/op/prefetch/prefetch_async.cpp
    src/ir/op/tensor_ops/broadcast.cpp
    src/ir/op/tensor_ops/elementwise.cpp
    src/ir/op/tensor_ops/matmul.cpp
    src/ir/op/tensor_ops/memory.cpp
    src/ir/op/tensor_ops/scatter_update.cpp
    src/ir/op/tensor_ops/reduction.cpp
    src/ir/op/tensor_ops/sort.cpp
    src/ir/op/tensor_ops/gather.cpp
    src/ir/op/tensor_ops/paged_gather.cpp
    src/ir/op/tensor_ops/scatter.cpp
    src/ir/op/tensor_ops/transform.cpp
    src/ir/op/tensor_ops/unary.cpp
    src/ir/op/array_ops/memory.cpp
    src/ir/op/testing.cpp
    src/ir/op/type_inference.cpp

    # IR - Arith
    src/ir/arith/analyzer.cpp
    src/ir/arith/const_int_bound.cpp
    src/ir/arith/modular_set.cpp
    src/ir/arith/rewrite_simplify.cpp
    src/ir/arith/canonical_simplify.cpp
    src/ir/arith/ir_mutator_with_analyzer.cpp
    src/ir/arith/transitive_comparison_analyzer.cpp
    src/ir/arith/int_set.cpp

    # IR - Transforms
    src/ir/transforms/dsa/allocation_plan.cpp
    src/ir/transforms/dsa/dsa_reuse_penalty_solver.cpp
    src/ir/transforms/dsa/memref_dsa_adapter.cpp
    src/ir/transforms/dsa/reuse_penalty_recognizer.cpp
    src/ir/transforms/allocate_memory_addr_pass.cpp
    src/ir/transforms/block_mx_scale_tensor_views_pass.cpp
    src/ir/transforms/block_nz_tensor_views_pass.cpp
    src/ir/transforms/canonicalize_tile_slice_pass.cpp
    src/ir/transforms/fold_no_op_reshape_pass.cpp
    src/ir/transforms/stamp_tfree_split_pass.cpp
    src/ir/transforms/insert_comm_fence_pass.cpp
    src/ir/transforms/materialize_runtime_scopes_pass.cpp
    src/ir/transforms/classify_iter_arg_carry_pass.cpp
    src/ir/transforms/fuse_create_assemble_to_slice_pass.cpp
    src/ir/transforms/memory_reuse_pass.cpp
    src/ir/transforms/memory_reuse/allocation_constraints.cpp
    src/ir/transforms/memory_reuse/lifetime_analysis.cpp
    src/ir/transforms/memory_reuse/packing.cpp
    src/ir/transforms/memory_reuse/semantic_aliases.cpp
    src/ir/transforms/memory_reuse/storage.cpp
    src/ir/transforms/memory_reuse/yield_fixup.cpp
    src/ir/transforms/normalize_return_order_pass.cpp
    src/ir/transforms/convert_tensor_to_tile_ops_pass.cpp
    src/ir/transforms/tensor_to_tile/gm_access.cpp
    src/ir/transforms/tensor_to_tile/incore_conversion.cpp
    src/ir/transforms/tensor_to_tile/output_propagation.cpp
    src/ir/transforms/tensor_to_tile/type_propagation.cpp
    src/ir/transforms/synthesize_allreduce_signals_pass.cpp
    src/ir/transforms/materialize_ccu_bindings.cpp
    src/ir/transforms/materialize_comm_domain_scopes_pass.cpp
    src/ir/transforms/lower_host_tensor_collectives_pass.cpp
    src/ir/transforms/lower_l2/ccu_collectives.cpp
    src/ir/transforms/lower_l2_tensor_collectives_pass.cpp
    src/ir/transforms/legalize_spmd_launches_pass.cpp
    src/ir/transforms/materialize_dist_tensor_ctx_pass.cpp
    src/ir/transforms/legalize_graph_boundary_pass.cpp
    src/ir/transforms/materialize_valid_shape_symbols_pass.cpp
    src/ir/transforms/lower_tile_to_buffer_pass.cpp
    src/ir/transforms/select_buffer_ir_functions_pass.cpp
    src/ir/transforms/optimize_orch_tensors_pass.cpp
    src/ir/transforms/derive_call_directions_pass.cpp
    src/ir/transforms/auto_derive_task_dependencies_pass.cpp
    src/ir/transforms/expand_manual_phase_fence_pass.cpp
    src/ir/transforms/convert_to_ssa_pass.cpp
    src/ir/transforms/ctrl_flow_transform_pass.cpp
    src/ir/transforms/flatten_call_expr_pass.cpp
    src/ir/transforms/infer_tile_memory_space_pass.cpp
    src/ir/transforms/insert_mx_scale_addr_pass.cpp
    src/ir/transforms/loop_invariant_mat_residency.cpp
    src/ir/transforms/inline_functions_pass.cpp
    src/ir/transforms/lower_graph_for_runtime_pass.cpp
    src/ir/transforms/materialize_simt_outputs_pass.cpp
    src/ir/transforms/outline_simt_scopes_pass.cpp
    src/ir/transforms/outline_reg_scopes_pass.cpp
    src/ir/transforms/specialize_simt_helpers_pass.cpp
    src/ir/transforms/init_memref.cpp
    src/ir/transforms/utils/reg_memory_analysis.cpp
    src/ir/transforms/lower_composite/lower_composite_all_to_all.cpp
    src/ir/transforms/lower_composite/lower_composite_all_to_all_v.cpp
    src/ir/transforms/lower_composite/lower_composite_allgather.cpp
    src/ir/transforms/lower_composite/lower_composite_allreduce.cpp
    src/ir/transforms/lower_composite/lower_composite_barrier.cpp
    src/ir/transforms/lower_composite/lower_composite_broadcast.cpp
    src/ir/transforms/lower_composite/lower_composite_builder.cpp
    src/ir/transforms/lower_composite/lower_composite_common.cpp
    src/ir/transforms/lower_composite/lower_composite_math.cpp
    src/ir/transforms/lower_composite/lower_composite_mx.cpp
    src/ir/transforms/lower_composite/lower_composite_reduce_scatter.cpp
    src/ir/transforms/lower_composite/lower_composite_rules.cpp
    src/ir/transforms/lower_composite/lower_composite_select.cpp
    src/ir/transforms/lower_composite_ops_pass.cpp
    src/ir/transforms/materialize_tensor_strides_pass.cpp
    src/ir/transforms/ir_property.cpp
    src/ir/transforms/mutator.cpp
    src/ir/transforms/normalize_stmt_structure_pass.cpp
    src/ir/transforms/op_conversion_registry.cpp
    src/ir/transforms/outline_incore_scopes_pass.cpp
    src/ir/transforms/outline_cluster_scopes_pass.cpp
    src/ir/transforms/deduplicate_outlined_kernels_pass.cpp
    src/ir/transforms/outline_hierarchy_scopes_pass.cpp
    src/ir/transforms/outline_graph_scopes_pass.cpp
    src/ir/transforms/expand_mixed_kernel/group_abi.cpp
    src/ir/transforms/expand_mixed_kernel/resident_mat.cpp
    src/ir/transforms/expand_mixed_kernel_pass.cpp
    src/ir/transforms/lower_auto_vector_split_pass.cpp
    src/ir/transforms/split_vector_kernel_pass.cpp
    src/ir/transforms/auto_tile_matmul_l0/analysis.cpp
    src/ir/transforms/auto_tile_matmul_l0/common.cpp
    src/ir/transforms/auto_tile_matmul_l0/pipeline_plan.cpp
    src/ir/transforms/auto_tile_matmul_l0/storage_contracts.cpp
    src/ir/transforms/auto_tile_matmul_l0_pass.cpp
    src/ir/transforms/window_externalization/analysis.cpp
    src/ir/transforms/window_externalization/callee_rewrite.cpp
    src/ir/transforms/window_externalization/common.cpp
    src/ir/transforms/window_externalization/localizers.cpp
    src/ir/transforms/window_externalization/orch_rewriter.cpp
    src/ir/transforms/window_externalization/pass.cpp
    src/ir/transforms/flatten_tile_nd_to_2d/acc_packing.cpp
    src/ir/transforms/flatten_tile_nd_to_2d/analysis.cpp
    src/ir/transforms/flatten_tile_nd_to_2d/batch_matmul.cpp
    src/ir/transforms/flatten_tile_nd_to_2d/pass.cpp
    src/ir/transforms/flatten_tile_nd_to_2d/rewrite.cpp
    src/ir/transforms/flatten_tile_nd_to_2d/rewrite_utils.cpp
    src/ir/transforms/flatten_tile_nd_to_2d/transpose.cpp
    src/ir/transforms/flatten_tile_nd_to_2d/verification.cpp
    src/ir/transforms/auto_layout/auto_layout_pass.cpp
    src/ir/transforms/auto_layout/extractor.cpp
    src/ir/transforms/auto_layout/model.cpp
    src/ir/transforms/auto_layout/solver.cpp
    src/ir/transforms/auto_layout/writer.cpp
    src/ir/transforms/legalize_tile_cast_pass.cpp
    src/ir/transforms/pass_context.cpp
    src/ir/transforms/passes.cpp
    src/ir/transforms/resolve_backend_op_layouts_pass.cpp
    src/ir/transforms/python_printer.cpp
    src/ir/transforms/python_printer_expr.cpp
    src/ir/transforms/python_printer_stmt.cpp
    src/ir/transforms/python_printer_type.cpp
    src/ir/transforms/simplify_pass.cpp
    src/ir/transforms/inject_gm_pipe_buffer_pass.cpp
    src/ir/transforms/unroll_loops_pass.cpp
    src/ir/transforms/skew_cross_core_pipeline_pass.cpp
    src/ir/transforms/lower_pipeline_loops_pass.cpp
    src/ir/transforms/lower_pipeline_to_slots_pass.cpp
    src/ir/transforms/canonicalize_io_order_pass.cpp
    src/ir/transforms/structural_comparison.cpp
    src/ir/transforms/utils/call_shape_binding.cpp
    src/ir/transforms/utils/signature_symbols.cpp
    src/ir/transforms/utils/acc_init_builder.cpp
    src/ir/transforms/utils/narrow_loop_carry.cpp
    src/ir/transforms/utils/buffer_root_collector.cpp
    src/ir/transforms/utils/core_affinity.cpp
    src/ir/transforms/utils/core_side_ops.cpp
    src/ir/transforms/utils/cross_core_pipe.cpp
    src/ir/transforms/utils/deep_clone_utils.cpp
    src/ir/transforms/utils/dead_code_elimination.cpp
    src/ir/transforms/utils/graph_replay_invariant.cpp
    src/ir/transforms/utils/l0_tile_chooser.cpp
    src/ir/transforms/utils/loop_state_repair.cpp
    src/ir/transforms/utils/tpop_tfree_finalizer.cpp
    src/ir/transforms/utils/normalize_stmt_structure.cpp
    src/ir/transforms/utils/op_predicates.cpp
    src/ir/transforms/utils/parent_stmt_analysis.cpp
    src/ir/transforms/utils/pipeline_loop_utils.cpp
    src/ir/transforms/utils/software_pipeline.cpp
    src/ir/transforms/utils/return_lineage_utils.cpp
    src/ir/transforms/utils/result_alias_utils.cpp
    src/ir/transforms/utils/scalar_offset_facts.cpp
    src/ir/transforms/utils/scalar_output_hoist.cpp
    src/ir/transforms/utils/scope_outline_utils.cpp
    src/ir/transforms/utils/split_axis_utils.cpp
    src/ir/transforms/utils/spmd_launch_utils.cpp
    src/ir/transforms/utils/stmt_dependency_analysis.cpp
    src/ir/transforms/utils/transform_utils.cpp
    src/ir/transforms/utils/wrapper_call_utils.cpp
    src/ir/transforms/utils/window_alias_utils.cpp
    src/ir/transforms/utils/window_view_utils.cpp
    src/ir/transforms/visitor.cpp

    # IR - Verifier
    src/ir/verifier/verifier.cpp
    src/ir/verifier/property_verifier_registry.cpp
    src/ir/verifier/mixed_kernel_expanded_verifier.cpp
    src/ir/verifier/verify_hard_syncall_occupancy.cpp
    src/ir/verifier/verify_aiv_split.cpp
    src/ir/verifier/verify_acc_compact.cpp
    src/ir/verifier/verify_acc_to_gm_store.cpp
    src/ir/verifier/verify_fixpipe_epilogue.cpp
    src/ir/verifier/verify_atomic_add_dtype.cpp
    src/ir/verifier/verify_acc_store_phase.cpp
    src/ir/verifier/verify_no_scalar_kernel_return.cpp
    src/ir/verifier/warning_in_param_written.cpp
    src/ir/verifier/verify_simt.cpp
    src/ir/verifier/verify_ssa_pass.cpp
    src/ir/verifier/verify_no_nested_call_pass.cpp
    src/ir/verifier/verify_no_nested_incore.cpp
    src/ir/verifier/verify_reg_scope.cpp
    src/ir/verifier/verify_break_continue_pass.cpp
    src/ir/verifier/verify_inline_functions_eliminated.cpp
    src/ir/verifier/verify_use_after_def.cpp
    src/ir/verifier/type_check_pass.cpp
    src/ir/verifier/verify_structured_ctrl_flow_pass.cpp
    src/ir/verifier/verify_out_param_pass.cpp
    src/ir/verifier/verify_array_not_escaped.cpp
    src/ir/verifier/verify_inout_use.cpp
    src/ir/verifier/verify_return_params_explicit.cpp
    src/ir/verifier/verify_hardware_loop_contract.cpp
    src/ir/verifier/verify_pipeline_loop_valid.cpp
    src/ir/verifier/verify_manual_deps_on_submit_only.cpp
    src/ir/verifier/verify_pipeline_resolved.cpp
    src/ir/verifier/verify_unroll_resolved.cpp
    src/ir/verifier/verify_iter_arg_carry_classified.cpp
    src/ir/verifier/verify_closed_type_symbols.cpp
    src/ir/verifier/verify_runtime_scope_lifetimes.cpp
    src/ir/verifier/verify_runtime_scopes_materialized.cpp
    src/ir/verifier/verify_call_directions.cpp
    src/ir/verifier/verify_tile_type_coherence.cpp
    src/ir/verifier/verify_buffer_ir.cpp
    src/ir/verifier/verify_tile_storage.cpp
    src/ir/verifier/verify_assign_type_symmetry.cpp
    src/ir/verifier/verify_graph_functions.cpp
    src/ir/verifier/verify_orchestration_references.cpp
    src/ir/verifier/verify_tensor_view_canonical.cpp
    src/ir/verifier/diagnostic_check_registry.cpp
    src/ir/verifier/warning_unused_var.cpp
    src/ir/verifier/warning_out_param_write_dropped.cpp
    src/ir/verifier/warning_scalar_write_line_shared.cpp
    src/ir/verifier/warning_signature_contract.cpp
    src/ir/verifier/perf_hint_tile_innermost_dim.cpp

    # IR - Serialization
    src/ir/serialization/deserializer.cpp
    src/ir/serialization/serializer.cpp
    src/ir/serialization/type_deserializers.cpp
    src/ir/serialization/type_registry.cpp

    # Codegen
    src/codegen/code_emitter.cpp
    src/codegen/codegen_preconditions.cpp
    src/codegen/codegen_base.cpp
    src/codegen/orchestration/orchestration_analysis.cpp
    src/codegen/orchestration/orchestration_codegen.cpp
    src/codegen/orchestration/orchestration_control_flow.cpp
    src/codegen/orchestration/orchestration_stmt_codegen.cpp
    src/codegen/orchestration/orchestration_task_deps.cpp
    src/codegen/orchestration/orchestration_task_dispatch.cpp
    src/codegen/orchestration/orchestration_tensor_codegen.cpp
    src/codegen/orchestration_op_registry.cpp
    src/codegen/pto/pto_codegen.cpp
    src/codegen/pto/reg_codegen.cpp
    src/codegen/pto/vf_codegen.cpp
    src/codegen/pto/simt_codegen.cpp
    src/codegen/pto/pto_buffer_codegen.cpp
    src/codegen/pto/pto_control_flow_codegen.cpp
    src/codegen/pto/pto_scalar_expr_codegen.cpp
    src/codegen/pto/pto_urma_codegen.cpp
    src/codegen/pto/pto_scalar_floor_div_mod_plan.cpp
    src/codegen/pto/pto_tensor_view_plan.cpp
    src/codegen/pto/pto_type_utils.cpp
    src/codegen/distributed/distributed_codegen.cpp
    src/codegen/distributed/distributed_op_registry.cpp
    src/codegen/distributed/distributed_ops_codegen.cpp
    src/codegen/distributed/distributed_scalar_expr_codegen.cpp
    src/codegen/tensor_op_codegen.cpp
    src/codegen/array_op_codegen.cpp

    # Backend
    src/backend/ascend/ascend_lowering_passes.cpp
    src/backend/ascend/910/backend_910.cpp
    src/backend/ascend/910/backend_910_ops.cpp
    src/backend/ascend/950/backend_950.cpp
    src/backend/ascend/950/backend_950_ops.cpp
    src/backend/ascend/ascend_buffer_ir_spec.cpp
    src/backend/ascend/ascend_cross_core_plan.cpp
    src/backend/ascend/ascend_kernel_abi.cpp
    src/backend/ascend/ascend_cast_spec.cpp
    src/backend/ascend/ascend_fixpipe_spec.cpp
    src/backend/ascend/ascend_flat_gather_spec.cpp
    src/backend/ascend/ascend_l0_spec.cpp
    src/backend/ascend/ascend_local_software_pipeline_spec.cpp
    src/backend/ascend/ascend_mx_spec.cpp
    src/backend/ascend/ascend_reg_spec.cpp
    src/backend/ascend/ascend_simt_spec.cpp
    src/backend/ascend/ascend_sync_resources.cpp
    src/backend/ascend/ascend_target_spec.cpp
    src/backend/ascend/ascend_urma_spec.cpp
    src/backend/ascend/isa_macro_resources.cpp
    src/backend/ascend/isa_macro_resources_validation.cpp
    src/backend/ascend/isa_macro_resources_npu.cpp
    src/backend/ascend/isa_macro_resources_comm.cpp
    src/backend/ascend/isa_macro_resources_protocol.cpp
    src/backend/common/backend.cpp
    src/backend/common/backend_config.cpp
    src/backend/common/backend_registry.cpp
    src/backend/common/buffer_conversion_recipes.cpp
    src/backend/common/buffer_indexed_recipes.cpp
    src/backend/common/buffer_elementwise_recipes.cpp
    src/backend/common/buffer_axis_recipes.cpp
    src/backend/common/buffer_transpose_recipe.cpp
    src/backend/common/buffer_view_semantics.cpp
    src/backend/ascend/pto_ops_common.cpp
    src/backend/ascend/pto_ops_shared.cpp
    src/backend/ascend/pto_ops_cast.cpp
    src/backend/ascend/pto_ops_select.cpp
    src/backend/ascend/pto_ops_elementwise.cpp
    src/backend/ascend/pto_ops_datamove.cpp
    src/backend/ascend/pto_ops_memory.cpp
    src/backend/ascend/pto_ops_crosscore.cpp
    src/backend/ascend/pto_ops_distributed.cpp
    src/backend/ascend/pto_ops_prefetch.cpp
    src/backend/common/soc.cpp
    src/backend/common/sync_resources.cpp
    src/sync/resource_catalog.cpp
)

if(PYPTO_BUILD_PYTHON_BINDINGS)
    add_subdirectory(python/bindings)
else()
    # A shared library retains translation units that register operators and backends
    # through static initializers, including registrations absent from the link graph.
    add_library(pypto_native SHARED ${PYPTO_SOURCES})
    target_include_directories(pypto_native PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/runtime/src/common)
    target_link_libraries(pypto_native PUBLIC libbacktrace PRIVATE msgpackc-cxx)
endif()

# Native unit tests run without the Python extension or a device runtime.
include(CTest)
if(BUILD_TESTING AND NOT SKBUILD_MODE)
    add_subdirectory(tests/ut/cpp)
endif()
