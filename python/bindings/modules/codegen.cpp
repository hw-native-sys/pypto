/*
 * Copyright (c) PyPTO Contributors.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 * -----------------------------------------------------------------------------------------------------------
 */

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <cstddef>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include "pypto/backend/common/backend.h"
#include "pypto/codegen/distributed/comm_layout.h"
#include "pypto/codegen/distributed/distributed_codegen.h"
#include "pypto/codegen/orchestration/orchestration_codegen.h"
#include "pypto/codegen/pto/pto_codegen.h"
#include "pypto/codegen/pto/pto_type_utils.h"

namespace nb = nanobind;

namespace pypto {
namespace python {

using namespace pypto::backend;  // NOLINT(build/namespaces)
using namespace pypto::codegen;  // NOLINT(build/namespaces)
using namespace pypto::ir;       // NOLINT(build/namespaces)

void BindCodegen(nb::module_& m) {
  // Create a new 'codegen' submodule
  nb::module_ codegen_module =
      m.def_submodule("codegen", "Code generation module for converting IR to pto-isa C++");

  codegen_module.def("data_type_to_mlir", &DataTypeToMLIR, nb::arg("dtype"),
                     "Return the PTO MLIR spelling of an element data type.");

  codegen_module.def(
      "_shmem_comm_layout",
      [] {
        namespace layout = pypto::codegen::distributed::comm_layout;
        return std::make_tuple(layout::kCommCtxSize, COMM_MAX_RANK_NUM, layout::kRankIdOffset,
                               layout::kRankNumOffset, offsetof(::CommContext, winSize),
                               layout::kWindowsInOffset, layout::kWindowsOutOffset,
                               layout::kCommBufferAlignmentBytes);
      },
      "Return the pinned runtime layout for Python SHMEM context packing.");

  nb::class_<VFHelper>(codegen_module, "VFHelper")
      .def_ro("kind", &VFHelper::kind)
      .def_ro("symbol", &VFHelper::symbol)
      .def_ro("adapter_symbol", &VFHelper::adapter_symbol)
      .def_ro("source", &VFHelper::source)
      .def_ro("parameter_types", &VFHelper::parameter_types)
      .def_ro("caller_parameter_types", &VFHelper::caller_parameter_types)
      .def_ro("parameter_effects", &VFHelper::parameter_effects)
      .def_ro("parameter_indices", &VFHelper::parameter_indices)
      .def_ro("capture_base_indices", &VFHelper::capture_base_indices)
      .def_ro("capture_byte_offsets", &VFHelper::capture_byte_offsets);
  nb::class_<PTOCodegenBundle>(codegen_module, "PTOCodegenBundle")
      .def_ro("caller_source", &PTOCodegenBundle::caller_source)
      .def_ro("helpers", &PTOCodegenBundle::helpers)
      .def_ro("entry_helpers", &PTOCodegenBundle::entry_helpers,
              "Every emitted InCore entry mapped to helper symbols in first-use order, without duplicates");

  // PTOCodegen - PTO assembly code generator
  nb::class_<PTOCodegen>(
      codegen_module, "PTOCodegen",
      "Code generator that transforms PyPTO IR to PTO assembly (.pto files). "
      "Generates PTO ISA instructions in SSA form with tile operations, control flow, and type "
      "annotations.")
      .def(nb::init<>(), "Create a PTO code generator (backend is always PTO)")
      .def("set_scalar_offset_program", &PTOCodegen::SetScalarOffsetProgram, nb::arg("program"),
           "Supply caller and launch facts for separately emitted kernel units.")
      .def("generate_bundle", &PTOCodegen::GenerateBundle, nb::arg("program"),
           nb::arg("emit_tile_addr") = true, nb::arg("emit_source_loc") = true,
           nb::arg("diagnostic_only") = false, nb::arg("buffer_id_sync") = false,
           "Generate all PTO modules. Diagnostic output keeps VF/SIMT regions in the combined listing.")
      .def("generate", &PTOCodegen::Generate, nb::arg("program"), nb::arg("emit_tile_addr") = true,
           nb::arg("emit_source_loc") = true,
           "Generate PTO assembly from PyPTO IR Program. Returns PTO assembly code string (.pto format) with "
           "instructions like tmul, tadd, FOR/ENDFOR, etc. When emit_tile_addr=False, pto.alloc_tile omits "
           "the "
           "physical addr operand so the ptoas PlanMemory pass allocates (--pto-level=level2). When "
           "emit_source_loc=False, operations carry no trailing MLIR loc(\"file\":line:col).");

  nb::class_<KernelRegistration>(codegen_module, "KernelRegistration")
      .def_ro("func_id", &KernelRegistration::func_id)
      .def_ro("code_name", &KernelRegistration::code_name)
      .def_ro("core_type", &KernelRegistration::core_type)
      .def_ro("signature", &KernelRegistration::signature);

  nb::class_<BuiltinSourceSpec>(codegen_module, "BuiltinSourceSpec", "Template artifact selected by codegen")
      .def_ro("template_dir", &BuiltinSourceSpec::template_dir)
      .def_ro("template_file", &BuiltinSourceSpec::template_file)
      .def_ro("output_path", &BuiltinSourceSpec::output_path)
      .def_ro("variables", &BuiltinSourceSpec::variables);

  nb::class_<CcuModule>(codegen_module, "CcuModule", "Callable-local native CCU module descriptor")
      .def_ro("ccu_id", &CcuModule::ccu_id)
      .def_ro("template_dir", &CcuModule::template_dir)
      .def_ro("variables", &CcuModule::variables)
      .def_ro("wrappers", &CcuModule::wrappers)
      .def_ro("source", &CcuModule::source)
      .def_ro("entry_symbol", &CcuModule::entry_symbol)
      .def_ro("parameter_size", &CcuModule::parameter_size)
      .def_ro("parameter_alignment", &CcuModule::parameter_alignment);

  // OrchestrationResult - result of orchestration code generation
  nb::class_<OrchestrationResult>(codegen_module, "OrchestrationResult",
                                  "Result of orchestration code generation")
      .def_ro("code", &OrchestrationResult::code, "Generated C++ orchestration code")
      .def_ro("kernel_registrations", &OrchestrationResult::kernel_registrations,
              "Runtime registrations keyed by code, core type and final tensor signature")
      .def_ro("builtin_sources", &OrchestrationResult::builtin_sources,
              "Template source artifacts with complete paths and substitutions")
      .def_ro("ccu_modules", &OrchestrationResult::ccu_modules,
              "Native CCU modules in callable-local ID order, shared by wrappers and config")
      .def_ro("orchestration_signature", &OrchestrationResult::orchestration_signature,
              "Orchestration entry per-tensor ArgDirection name list (scalars excluded), in "
              "orch_args tensor order; sets the ChipCallable signature");

  // Free functions for orchestration codegen (backend-agnostic)
  codegen_module.def(
      "generate_orchestration", &GenerateOrchestration, nb::arg("program"), nb::arg("func"),
      nb::arg("runtime") = std::nullopt,
      "Generate C++ orchestration code for a function.\n\n"
      "Uses simpler runtime API (rt_submit_task, make_tensor_external, etc.).\n"
      "This is backend-agnostic.\n\n"
      "Args:\n"
      "    program: The IR Program containing all functions\n"
      "    func: The orchestration function to generate code for\n"
      "    runtime: Target runtime. Defaults to the active PassContext or the default runtime.\n\n"
      "Returns:\n"
      "    OrchestrationResult with generated code and function metadata");

  nb::class_<BuiltinNextLevelSpec>(codegen_module, "BuiltinNextLevelSpec",
                                   "Materialization spec for a compiler-generated builtin chip callable")
      .def_ro("op_name", &BuiltinNextLevelSpec::op_name, "Internal builtin op name")
      .def_ro("variant", &BuiltinNextLevelSpec::variant, "Callable key and next_levels subdirectory name")
      .def_ro("entry_symbol", &BuiltinNextLevelSpec::entry_symbol, "Sanitized C ABI entry symbol")
      .def_ro("template_dir", &BuiltinNextLevelSpec::template_dir, "Package resource template directory")
      .def_ro("template_vars", &BuiltinNextLevelSpec::template_vars,
              "Template variables supplied by the builtin op codegen handler");

  // DistributedCodegen - Distributed Python code generator for Linqu runtime
  nb::class_<DistributedCodegen>(codegen_module, "DistributedCodegen",
                                 "Distributed codegen for Linqu hierarchy runtime Python code")
      .def(nb::init<>(), "Create a distributed code generator")
      .def("generate", &DistributedCodegen::Generate, nb::arg("program"),
           nb::arg("chip_results") = std::map<std::string, OrchestrationResult>{},
           nb::arg("host_tensor_indices") = std::map<std::string, std::vector<std::size_t>>{},
           nb::arg("use_calendar") = false,
           "Generate distributed Python code from IR Program.\n\n"
           "Args:\n"
           "    program: The IR Program (after OutlineHierarchyScopes)\n"
           "    chip_results: Generated CHIP artifacts; required for CCU registrations\n"
           "    host_tensor_indices: HOST tensor slots for each CHIP callable\n"
           "    use_calendar: Honor per-CHIP outer_calendar_hash overrides on A5 HBG\n\n"
           "Returns:\n"
           "    Complete Python source code as a string")
      .def("get_ordering_token_counts", &DistributedCodegen::GetOrderingTokenCounts,
           "Maximum number of trailing INOUT ordering tensors per CHIP callable.")
      .def("get_builtin_next_level_specs", &DistributedCodegen::GetBuiltinNextLevelSpecs,
           "Return builtin chip-callable variants requested during the last generate() call.");

  codegen_module.def("infer_function_core_type", &InferFunctionCoreType, nb::arg("func"),
                     "Infer the core type (CUBE or VECTOR) of a function from its operations.\n\n"
                     "Args:\n"
                     "    func: The function to infer core type for\n\n"
                     "Returns:\n"
                     "    CoreType.CUBE or CoreType.VECTOR");

  codegen_module.def("collect_vars_from_shape_expr", &CollectVarsFromShapeExpr, nb::arg("expr"),
                     "Collect Vars from a tensor-shape expression in first-seen DFS order.\n\n"
                     "Used by the Python kernel-wrapper codegen to recover dynamic dims from "
                     "`tensor->shapes[]`. The same walk drives the trailing `%argN: index` params "
                     "emitted onto the `func.func` signature, so the wrapper and the compiled "
                     "function stay in lockstep by construction (single source of truth).\n\n"
                     "Args:\n"
                     "    expr: Tensor-shape expression (a dim from TensorType.shape).\n\n"
                     "Returns:\n"
                     "    list[Var]: Vars in first-seen DFS order, deduped within this single call.");
  codegen_module.def("collect_tensor_shape_dyn_vars", &CollectTensorShapeDynVars, nb::arg("func"),
                     "Return ordered trailing shape arguments, excluding explicit scalar parameters.");
}

}  // namespace python
}  // namespace pypto
