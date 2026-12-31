# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_executable(pypto_dsa_reuse_penalty_solver_test
    dsa_reuse_penalty_solver_test.cpp
    ${CMAKE_SOURCE_DIR}/src/core/backtrace.cpp
    ${CMAKE_SOURCE_DIR}/src/core/error.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/core.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/transforms/dsa/dsa_reuse_penalty_solver.cpp
)

target_include_directories(pypto_dsa_reuse_penalty_solver_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(pypto_dsa_reuse_penalty_solver_test PRIVATE libbacktrace)

add_test(
    NAME pypto_dsa_reuse_penalty_solver_test
    COMMAND pypto_dsa_reuse_penalty_solver_test
)

add_executable(pypto_dsa_pipeline_adapter_test dsa_pipeline_adapter_test.cpp)
target_link_libraries(pypto_dsa_pipeline_adapter_test PRIVATE pypto_native_objects)
target_compile_options(pypto_dsa_pipeline_adapter_test PRIVATE -UNDEBUG)
add_test(NAME pypto_dsa_pipeline_adapter_test COMMAND pypto_dsa_pipeline_adapter_test)

add_executable(pypto_structural_comparison_arena_test structural_comparison_arena_test.cpp)
target_include_directories(pypto_structural_comparison_arena_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
# Keep assert-based checks enabled in release builds as well.
target_compile_options(pypto_structural_comparison_arena_test PRIVATE -UNDEBUG)
add_test(NAME pypto_structural_comparison_arena_test COMMAND pypto_structural_comparison_arena_test)

add_executable(pypto_bounded_kernel_index_test bounded_kernel_index_test.cpp)
target_include_directories(pypto_bounded_kernel_index_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(pypto_bounded_kernel_index_test PRIVATE -UNDEBUG)
add_test(NAME pypto_bounded_kernel_index_test COMMAND pypto_bounded_kernel_index_test)

add_executable(pypto_vf_ir_contract_test
    vf_ir_contract_test.cpp
    ${CMAKE_SOURCE_DIR}/src/core/backtrace.cpp
    ${CMAKE_SOURCE_DIR}/src/core/error.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/core.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/expr.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/control_flow_body.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/type.cpp
)
target_include_directories(pypto_vf_ir_contract_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(pypto_vf_ir_contract_test PRIVATE libbacktrace)
# Keep assert-based contract checks enabled in release builds as well.
target_compile_options(pypto_vf_ir_contract_test PRIVATE -UNDEBUG)
# Invalid RegKind, wide RegKind, and HardwareLoopPolicy values, respectively.
add_test(NAME pypto_vf_ir_contract_test COMMAND pypto_vf_ir_contract_test 3 255 2)

# Test native construction and query contracts without Python or a device runtime.
add_executable(pypto_sync_resource_catalog_test
    sync_resource_catalog_test.cpp
    ${CMAKE_SOURCE_DIR}/src/core/backtrace.cpp
    ${CMAKE_SOURCE_DIR}/src/core/error.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/core.cpp
    ${CMAKE_SOURCE_DIR}/src/sync/resource_catalog.cpp
)
target_include_directories(pypto_sync_resource_catalog_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(pypto_sync_resource_catalog_test PRIVATE libbacktrace)
# Assertions enforce catalog invariants in release builds as well.
target_compile_options(pypto_sync_resource_catalog_test PRIVATE -UNDEBUG)
add_test(NAME pypto_sync_resource_catalog_test COMMAND pypto_sync_resource_catalog_test)

# Keep rule validation independent of concrete backend registrations and Python bindings.
add_executable(pypto_sync_isa_macro_resources_test
    sync_isa_macro_resources_test.cpp
    ${CMAKE_SOURCE_DIR}/src/core/backtrace.cpp
    ${CMAKE_SOURCE_DIR}/src/core/error.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/core.cpp
    ${CMAKE_SOURCE_DIR}/src/sync/resource_catalog.cpp
    ${CMAKE_SOURCE_DIR}/src/backend/ascend/isa_macro_resources_validation.cpp
)
target_include_directories(pypto_sync_isa_macro_resources_test PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(pypto_sync_isa_macro_resources_test PRIVATE libbacktrace)
target_compile_options(pypto_sync_isa_macro_resources_test PRIVATE -UNDEBUG)
add_test(NAME pypto_sync_isa_macro_resources_test COMMAND pypto_sync_isa_macro_resources_test)

add_executable(pypto_backend_extension_test backend_extension_test.cpp)
target_link_libraries(pypto_backend_extension_test PRIVATE pypto_native_objects)
target_compile_options(pypto_backend_extension_test PRIVATE -UNDEBUG)
add_test(NAME pypto_backend_extension_test COMMAND pypto_backend_extension_test)

add_executable(pypto_op_cost_test op_cost_test.cpp)
target_link_libraries(pypto_op_cost_test PRIVATE pypto_native_objects)
target_compile_options(pypto_op_cost_test PRIVATE -UNDEBUG)
add_test(NAME pypto_op_cost_test COMMAND pypto_op_cost_test)

add_executable(pypto_signature_contract_test signature_contract_test.cpp)
target_link_libraries(pypto_signature_contract_test PRIVATE pypto_native_objects)
target_compile_options(pypto_signature_contract_test PRIVATE -UNDEBUG)
add_test(NAME pypto_signature_contract_test COMMAND pypto_signature_contract_test)

add_executable(pypto_tile_storage_plan_test tile_storage_plan_test.cpp)
target_include_directories(pypto_tile_storage_plan_test PRIVATE ${CMAKE_SOURCE_DIR})
target_link_libraries(pypto_tile_storage_plan_test PRIVATE pypto_native_objects)
target_compile_options(pypto_tile_storage_plan_test PRIVATE -UNDEBUG)
add_test(NAME pypto_tile_storage_plan_test COMMAND pypto_tile_storage_plan_test)

# auto_name_utils.h is header-only, so this needs neither the core library nor Python.
# It does need libbacktrace: auto_name_utils.h includes pypto/core/error.h, which includes
# <backtrace.h>. That header is the vendored one, reachable only through the imported
# libbacktrace target's INTERFACE_INCLUDE_DIRECTORIES -- without the link, the compiler
# silently resolves <backtrace.h> against its own bundled copy where one exists, and fails
# outright where it does not. The link also carries the build-order dependency on
# project_libbacktrace, which generates the header.
add_executable(pypto_auto_name_reserve_test auto_name_reserve_test.cpp)
target_include_directories(pypto_auto_name_reserve_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(pypto_auto_name_reserve_test PRIVATE libbacktrace)
# Keep the assert-based contract checks enabled in release builds as well.
target_compile_options(pypto_auto_name_reserve_test PRIVATE -UNDEBUG)
add_test(NAME pypto_auto_name_reserve_test COMMAND pypto_auto_name_reserve_test)
