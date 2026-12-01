# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

# nanobind Python bindings

# Collect all binding source files
set(PYPTO_BINDING_SOURCES
    bindings.cpp
    modules/error.cpp
    modules/core.cpp
    modules/logging.cpp
    modules/testing.cpp
    modules/ir.cpp
    modules/ir_builder.cpp
    modules/passes.cpp
    modules/codegen.cpp
    modules/backend.cpp
    modules/sync.cpp
    modules/arith.cpp
    modules/functor.cpp
)

# Make paths absolute
list(TRANSFORM PYPTO_SOURCES PREPEND "${CMAKE_SOURCE_DIR}/")

# Make paths absolute
list(TRANSFORM PYPTO_BINDING_SOURCES PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/")

# Export to parent scope
set(PYPTO_BINDING_SOURCES ${PYPTO_BINDING_SOURCES} PARENT_SCOPE)

# Set binding include directory
set(PYPTO_BINDING_INCLUDE_DIR ${CMAKE_CURRENT_SOURCE_DIR} PARENT_SCOPE)

# Share the native objects with C++ tests. Linking the object library directly
# retains the translation units that register operators during initialization.
add_library(pypto_native_objects OBJECT ${PYPTO_SOURCES})
set_target_properties(pypto_native_objects PROPERTIES
    POSITION_INDEPENDENT_CODE ON
    CXX_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
)
nanobind_opt_size(pypto_native_objects)
if(COMMAND nanobind_disable_stack_protector)
    nanobind_disable_stack_protector(pypto_native_objects)
endif()

nanobind_add_module(${LIBRARY_NAME} ${PYPTO_BINDING_SOURCES})
target_link_libraries(${LIBRARY_NAME} PRIVATE pypto_native_objects)

# Define PYPTO_DEBUG only for Debug builds so nanobind leak warnings are
# suppressed in RelWithDebInfo (the default) and Release. Uses a generator
# expression for multi-config generator compatibility.
target_compile_definitions(${LIBRARY_NAME} PRIVATE $<$<CONFIG:Debug>:PYPTO_DEBUG>)

# Link with libbacktrace and msgpack.
# runtime/src/common is added so distributed codegen can consume the runtime
# ABI header `platform_comm/comm_context.h` for compile-time layout asserts
# (see include/pypto/codegen/distributed/comm_layout.h).
target_include_directories(${LIBRARY_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(pypto_native_objects PUBLIC
    ${CMAKE_SOURCE_DIR}/runtime/src/common
)
# Public PyPTO headers include backtrace.h and msgpack.hpp. Propagate both
# include directories to the nanobind module and native test consumers.
target_link_libraries(pypto_native_objects PUBLIC libbacktrace msgpackc-cxx)

# Handle installation based on build mode
if(SKBUILD_MODE)
    # scikit-build-core: install to the wheel
    install(TARGETS ${LIBRARY_NAME} DESTINATION .)
    # Install dSYM debug symbols on macOS
    if(APPLE)
        install(DIRECTORY $<TARGET_FILE:${LIBRARY_NAME}>.dSYM
            DESTINATION .
            OPTIONAL
        )
    endif()
else()
    # Native CMake: output to local python directory for development
    set_target_properties(${LIBRARY_NAME} PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_SOURCE_DIR}/python/pypto
    )
endif()

# Generate dSYM on macOS for libbacktrace debug symbols
pypto_add_apple_dsymutil(${LIBRARY_NAME})

option(PYPTO_BUILD_TORCH_NPU "Build optional torch_npu lifecycle adapter" OFF)
if(PYPTO_BUILD_TORCH_NPU)
    add_subdirectory(torch)
endif()
