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
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <string>
#include <utility>
#include <vector>

#include "../module.h"
#include "pypto/ir/builder.h"
#include "pypto/ir/core.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace nb = nanobind;

namespace pypto {
namespace python {

using namespace pypto::ir;  // NOLINT(build/namespaces)

void BindIRBuilder(nb::module_& m) {
  // Get or create ir submodule
  nb::module_ ir = m.attr("ir");

  // IRBuilder class
  nb::class_<IRBuilder>(ir, "IRBuilder",
                        "IR Builder for incremental IR construction with context management.\n\n"
                        "The IRBuilder provides a stateful API for building IR incrementally using\n"
                        "Begin/End patterns. It maintains a context stack to track nested scopes\n"
                        "and validates proper construction.")
      .def(nb::init<>(), "Create a new IR builder")

      // Function building
      .def(
          "begin_function",
          [](IRBuilder& self, const std::string& name, const Span& span, FunctionType type,
             std::optional<Level> level, std::optional<Role> role, const nb::object& attrs_or_none,
             bool requires_runtime_binding, FunctionIRStage ir_stage) {
            self.BeginFunction(name, span, type, level, role, ConvertAttrsFromPython(attrs_or_none),
                               requires_runtime_binding, ir_stage);
          },
          nb::arg("name"), nb::arg("span"), nb::arg("type") = FunctionType::Opaque,
          nb::arg("level") = nb::none(), nb::arg("role") = nb::none(), nb::arg("attrs") = nb::none(),
          nb::arg("requires_runtime_binding") = false, nb::arg("ir_stage") = FunctionIRStage::Functional,
          "Begin building a function.\n\n"
          "Creates a new function context. Must be closed with end_function().\n\n"
          "Args:\n"
          "    name: Function name\n"
          "    span: Source location for function definition\n"
          "    type: Function type (default: Opaque)\n"
          "    level: Hierarchy level (default: None)\n"
          "    role: Function role (default: None)\n"
          "    attrs: Function-level attributes dict (default: None)\n"
          "    requires_runtime_binding: True for abstract SubWorkers bound at runtime (default: False)\n"
          "    ir_stage: Function body representation (default: Functional)\n\n"
          "Raises:\n"
          "    RuntimeError: If already inside a function (nested functions not allowed)")

      .def("func_arg", &IRBuilder::FuncArg, nb::arg("name"), nb::arg("type"), nb::arg("span"),
           nb::arg("direction") = ParamDirection::In,
           "Add a function parameter.\n\n"
           "Must be called within a function context.\n\n"
           "Args:\n"
           "    name: Parameter name\n"
           "    type: Parameter type\n"
           "    span: Source location for parameter\n"
           "    direction: Parameter direction (default: In)\n\n"
           "Returns:\n"
           "    Var: Variable representing the parameter\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a function context")

      .def("return_type", &IRBuilder::ReturnType, nb::arg("type"),
           "Add a return type to the current function.\n\n"
           "Can be called multiple times for multiple return types.\n\n"
           "Args:\n"
           "    type: Return type\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a function context")

      .def(
          "add_function_attrs",
          [](IRBuilder& self, const nb::object& attrs_or_none) {
            self.AddFunctionAttrs(ConvertAttrsFromPython(attrs_or_none));
          },
          nb::arg("attrs"),
          "Merge attributes into the current function.\n\n"
          "Attributes normally arrive at begin_function(). A pl.func_attr({...}) body\n"
          "prologue is evaluated only after the parameters bind — which is what lets an\n"
          "attribute reference a parameter — so it merges here instead.\n\n"
          "Args:\n"
          "    attrs: Attribute dict to merge\n\n"
          "Raises:\n"
          "    RuntimeError: If not inside a function context\n"
          "    ValueError: If a key is already present (attrs are unique-keyed)")

      .def("begin_simt_scope", &IRBuilder::BeginSimtScope, nb::arg("block_dims"), nb::arg("span"))
      .def("end_simt_scope", &IRBuilder::EndSimtScope, nb::arg("span"),
           nb::arg("private_scalars") = std::vector<VarPtr>{})
      .def("begin_reg_scope", &IRBuilder::BeginRegScope, nb::arg("span"), nb::arg("auto_sync") = true,
           "Begin an implicit-capture register region")
      .def("emit_reg_mem_bar", &IRBuilder::EmitRegMemBar, nb::arg("kind"), nb::arg("span"))
      .def("end_reg_scope", &IRBuilder::EndRegScope, nb::arg("span"), "End a register region")
      .def(
          "emit_reg",
          [](IRBuilder& self, const std::string& name, const std::string& op_name,
             const std::vector<ExprPtr>& args, const nb::dict& kwargs,
             const Span& span) { return self.EmitReg(name, op_name, args, ConvertKwargsDict(kwargs), span); },
          nb::arg("name"), nb::arg("op_name"), nb::arg("args"), nb::arg("kwargs"), nb::arg("span"),
          "Infer, validate and assign a register operation inside the open RegScope.\n\n"
          "Returns:\n"
          "    Var: Variable bound to the operation result\n\n"
          "Raises:\n"
          "    ValueError: If op_name is not a reg.* operation or no RegScope is open")
      .def("emit_reg_store", &IRBuilder::EmitRegStore, nb::arg("name"), nb::arg("tile"), nb::arg("offset"),
           nb::arg("value"), nb::arg("mask").none(), nb::arg("span"), nb::kw_only(),
           nb::arg("block_stride") = nb::none(), "Assign a register store's Tile alias result")
      .def("end_function", &IRBuilder::EndFunction, nb::arg("end_span"),
           "End building a function.\n\n"
           "Finalizes the function and returns it.\n\n"
           "Args:\n"
           "    end_span: Source location for end of function\n\n"
           "Returns:\n"
           "    Function: The built function\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a function context")

      // For loop building
      .def(
          "begin_for_loop",
          [](IRBuilder& self, const VarPtr& loop_var, const ExprPtr& start, const ExprPtr& stop,
             const ExprPtr& step, const Span& span, ForKind kind, const nb::object& attrs_or_none,
             HardwareLoopPolicy policy) {
            self.BeginForLoop(loop_var, start, stop, step, span, kind, ConvertAttrsFromPython(attrs_or_none),
                              policy);
          },
          nb::arg("loop_var"), nb::arg("start"), nb::arg("stop"), nb::arg("step"), nb::arg("span"),
          nb::arg("kind") = ForKind::Sequential, nb::arg("attrs") = nb::none(),
          nb::arg("hardware_loop_policy") = HardwareLoopPolicy::Auto,
          "Begin building a for loop.\n\n"
          "Creates a new for loop context. Must be closed with end_for_loop().\n\n"
          "Args:\n"
          "    loop_var: Loop variable\n"
          "    start: Start value expression\n"
          "    stop: Stop value expression\n"
          "    step: Step value expression\n"
          "    span: Source location for loop definition\n"
          "    kind: Loop kind (Sequential or Parallel, default: Sequential)\n"
          "    attrs: Loop-level attributes (default: empty)\n"
          "    hardware_loop_policy: Auto (default) or Require. Require needs a Sequential\n"
          "        loop inside RegScope, INDEX start=0 and step=1, and empty attrs.\n\n"
          "Raises:\n"
          "    RuntimeError: If not inside a valid context\n"
          "    ValueError: If the current context is a program")

      .def("add_iter_arg", &IRBuilder::AddIterArg, nb::arg("iter_arg"),
           "Add an iteration argument to the current for loop.\n\n"
           "Iteration arguments are loop-carried values (SSA-style).\n\n"
           "Args:\n"
           "    iter_arg: Iteration argument with initial value\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a for loop context")

      .def("add_return_var", &IRBuilder::AddReturnVar, nb::arg("var"),
           "Add a return variable to the current for loop.\n\n"
           "Return variables capture the final values of iteration arguments.\n"
           "Must match the number of iteration arguments.\n\n"
           "Args:\n"
           "    var: Return variable\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a for loop context")

      .def("end_for_loop", &IRBuilder::EndForLoop, nb::arg("end_span"),
           "End building a for loop.\n\n"
           "Finalizes the loop and returns it.\n\n"
           "Args:\n"
           "    end_span: Source location for end of loop\n\n"
           "Returns:\n"
           "    ForStmt: The built for statement\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a for loop context\n"
           "    RuntimeError: If number of return variables doesn't match iteration arguments")

      // While loop building
      .def("begin_while_loop", &IRBuilder::BeginWhileLoop, nb::arg("condition"), nb::arg("span"),
           "Begin building a while loop.\n\n"
           "Creates a new while loop context. Must be closed with end_while_loop().\n\n"
           "Args:\n"
           "    condition: Condition expression\n"
           "    span: Source location for loop definition\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a valid context\n"
           "    ValueError: If the current context is a program")

      .def("add_while_iter_arg", &IRBuilder::AddWhileIterArg, nb::arg("iter_arg"),
           "Add an iteration argument to the current while loop.\n\n"
           "Iteration arguments are loop-carried values (SSA-style).\n\n"
           "Args:\n"
           "    iter_arg: Iteration argument with initial value\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a while loop context")

      .def("add_while_return_var", &IRBuilder::AddWhileReturnVar, nb::arg("var"),
           "Add a return variable to the current while loop.\n\n"
           "Return variables capture the final values of iteration arguments.\n\n"
           "Args:\n"
           "    var: Return variable\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a while loop context")

      .def("set_while_loop_condition", &IRBuilder::SetWhileLoopCondition, nb::arg("condition"),
           "Set the condition for the current while loop.\n\n"
           "Used to update the loop condition after setting up iter_args. This allows\n"
           "the condition to reference iter_arg variables that are defined in the loop.\n\n"
           "Args:\n"
           "    condition: New condition expression\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a while loop context")

      .def("end_while_loop", &IRBuilder::EndWhileLoop, nb::arg("end_span"),
           "End building a while loop.\n\n"
           "Finalizes the loop and returns it.\n\n"
           "Args:\n"
           "    end_span: Source location for end of loop\n\n"
           "Returns:\n"
           "    WhileStmt: The built while statement\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a while loop context\n"
           "    RuntimeError: If number of return variables doesn't match iteration arguments")

      // If statement building
      .def("begin_if", &IRBuilder::BeginIf, nb::arg("condition"), nb::arg("span"),
           "Begin building an if statement.\n\n"
           "Creates a new if context. Must be closed with end_if().\n\n"
           "Args:\n"
           "    condition: Condition expression\n"
           "    span: Source location for if statement\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a valid context\n"
           "    ValueError: If the current context is a program")

      .def("begin_else", &IRBuilder::BeginElse, nb::arg("span"),
           "Begin the else branch of the current if statement.\n\n"
           "Must be called after building the then branch.\n\n"
           "Args:\n"
           "    span: Source location for else keyword\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside an if context\n"
           "    RuntimeError: If else branch already begun")

      .def("add_if_return_var", &IRBuilder::AddIfReturnVar, nb::arg("var"),
           "Add a return variable to the current if statement.\n\n"
           "Return variables are used for SSA phi nodes.\n\n"
           "Args:\n"
           "    var: Return variable\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside an if context")

      .def("end_if", &IRBuilder::EndIf, nb::arg("end_span"),
           "End building an if statement.\n\n"
           "Finalizes the if statement and returns it.\n\n"
           "Args:\n"
           "    end_span: Source location for end of if\n\n"
           "Returns:\n"
           "    IfStmt: The built if statement\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside an if context")

      // Scope building
      .def(
          "begin_scope",
          [](IRBuilder& self, ScopeKind scope_kind, const Span& span, std::optional<Level> level,
             std::optional<Role> role, std::optional<SplitMode> split, std::string name_hint,
             ExprPtr core_num, std::optional<bool> sync_start, std::optional<bool> manual,
             const nb::object& attrs_or_none) {
            self.BeginScope(scope_kind, span, level, role, split, std::move(name_hint), std::move(core_num),
                            sync_start, manual, ConvertAttrsFromPython(attrs_or_none));
          },
          nb::arg("scope_kind"), nb::arg("span"), nb::arg("level") = nb::none(), nb::arg("role") = nb::none(),
          nb::arg("split") = nb::none(), nb::arg("name_hint") = "", nb::arg("core_num") = nb::none(),
          nb::arg("sync_start") = nb::none(), nb::arg("manual") = nb::none(), nb::arg("attrs") = nb::none(),
          "Begin building a scope statement.\n\n"
          "Creates a new scope context. Must be closed with end_scope().\n\n"
          "Args:\n"
          "    scope_kind: The kind of scope (e.g., ScopeKind.InCore)\n"
          "    span: Source location for scope statement\n"
          "    level: Hierarchy level (default: None)\n"
          "    role: Hierarchy scope role (default: None)\n"
          "    split: Split mode for cross-core transfer (default: None)\n"
          "    name_hint: User-provided scope name hint (default: empty, auto-generated)\n"
          "    core_num: SPMD block count expression (default: None)\n"
          "    sync_start: Require sync-start for SPMD dispatch (default: None)\n"
          "    manual: Required for ScopeKind.Runtime — True for MANUAL scope, "
          "False for AUTO (default: None)\n"
          "    attrs: Scope-level metadata (key-value list). Used to attach\n"
          "        per-scope attributes such as ``manual_dep_edges`` /\n"
          "        ``task_id_var`` that ``OutlineIncoreScopes`` /\n"
          "        ``OutlineHierarchyScopes`` propagate onto the synthesised\n"
          "        ``Call``.\n\n"
          "Raises:\n"
          "    ValueError: If there is no valid enclosing context or the current\n"
          "        context is a program")
      .def(
          "end_scope",
          [](IRBuilder& self, const Span& end_span, std::vector<int64_t> devices,
             std::vector<WindowBufferPtr> slots, const nb::object& attrs, std::vector<std::string> engines) {
            return self.EndScope(end_span, std::move(devices), std::move(slots),
                                 ConvertAttrsFromPython(attrs, false), std::move(engines));
          },
          nb::arg("end_span"), nb::arg("devices") = std::vector<int64_t>{},
          nb::arg("slots") = std::vector<WindowBufferPtr>{}, nb::arg("attrs") = nb::none(),
          nb::arg("engines") = std::vector<std::string>{},
          "End building a scope statement.\n\n"
          "Finalizes the scope statement and returns it.\n\n"
          "Args:\n"
          "    end_span: Source location for end of scope\n\n"
          "Returns:\n"
          "    ScopeStmt: The built scope statement\n\n"
          "Raises:\n"
          "    RuntimeError: If not inside a scope context")

      // Statement recording
      .def("set_yield", &IRBuilder::SetYield, nb::arg("values"), nb::arg("span"),
           "Set the current control-flow body results")
      .def("emit", &IRBuilder::Emit, nb::arg("stmt"),
           "Emit a statement in the current context.\n\n"
           "Adds a statement to the current context's statement list.\n\n"
           "Args:\n"
           "    stmt: Statement to emit\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a valid context")

      .def("push_pending_leading_comments", &IRBuilder::PushPendingLeadingComments, nb::arg("comments"),
           "Push leading comments onto the pending stack.\n\n"
           "The DSL parser calls this before dispatching to a parse_* helper.\n"
           "The first stmt emitted in the same context as the push absorbs the\n"
           "queued comments through its ctor path. Pair every push with exactly\n"
           "one pop_pending_leading_comments.")

      .def("pop_pending_leading_comments", &IRBuilder::PopPendingLeadingComments,
           "Pop the top pending entry, returning whatever stayed unconsumed.\n\n"
           "If the dispatched helper emitted a matching stmt, the result is empty.\n"
           "Otherwise the parser re-queues the returned comments onto the next line.")

      .def("assign", &IRBuilder::Assign, nb::arg("var"), nb::arg("value"), nb::arg("span"),
           "Create an assignment statement and emit it.\n\n"
           "Convenience method that creates and emits an assignment.\n\n"
           "Args:\n"
           "    var: Variable to assign to\n"
           "    value: Expression value\n"
           "    span: Source location for assignment\n\n"
           "Returns:\n"
           "    AssignStmt: The created assignment statement\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a valid context")

      .def("var", &IRBuilder::Var, nb::arg("name"), nb::arg("type"), nb::arg("span"),
           "Create a variable (does not emit).\n\n"
           "Helper to create a variable. User must create assignment separately.\n\n"
           "Args:\n"
           "    name: Variable name\n"
           "    type: Variable type\n"
           "    span: Source location\n\n"
           "Returns:\n"
           "    Var: The created variable")

      .def("return_", nb::overload_cast<const std::vector<ExprPtr>&, const Span&>(&IRBuilder::Return),
           nb::arg("values"), nb::arg("span"),
           "Create a return statement and emit it.\n\n"
           "Convenience method that creates and emits a return statement.\n\n"
           "Args:\n"
           "    values: List of expressions to return\n"
           "    span: Source location for return statement\n\n"
           "Returns:\n"
           "    ReturnStmt: The created return statement\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a valid context")

      .def("return_", nb::overload_cast<const Span&>(&IRBuilder::Return), nb::arg("span"),
           "Create an empty return statement and emit it.\n\n"
           "Convenience method that creates and emits an empty return statement.\n\n"
           "Args:\n"
           "    span: Source location for return statement\n\n"
           "Returns:\n"
           "    ReturnStmt: The created return statement\n\n"
           "Raises:\n"
           "    RuntimeError: If not inside a valid context")

      // Context state queries
      .def("in_function", &IRBuilder::InFunction,
           "Check if currently inside a function.\n\n"
           "Returns:\n"
           "    bool: True if inside a function context")

      .def("in_loop", &IRBuilder::InLoop,
           "Check if currently inside a for loop.\n\n"
           "Returns:\n"
           "    bool: True if inside a for loop context")

      .def("in_if", &IRBuilder::InIf,
           "Check if currently inside an if statement.\n\n"
           "Returns:\n"
           "    bool: True if inside an if statement context")

      .def("in_program", &IRBuilder::InProgram,
           "Check if currently inside a program.\n\n"
           "Returns:\n"
           "    bool: True if inside a program context")

      // Program building
      .def("begin_program", &IRBuilder::BeginProgram, nb::arg("name"), nb::arg("span"),
           "Begin building a program.\n\n"
           "Creates a new program context. Must be closed with end_program().\n\n"
           "Args:\n"
           "    name: Program name\n"
           "    span: Source location for program definition\n\n"
           "Raises:\n"
           "    ValueError: If any builder context is already open")

      .def("declare_function", &IRBuilder::DeclareFunction, nb::arg("func_name"),
           "Declare a function in the current program.\n\n"
           "Creates a GlobalVar for the function that can be used in Call expressions\n"
           "before the function is fully built. This enables cross-function calls.\n\n"
           "Args:\n"
           "    func_name: Function name to declare\n\n"
           "Returns:\n"
           "    GlobalVar: GlobalVar that can be used in Call expressions\n\n"
           "Raises:\n"
           "    ValueError: If not inside a program context or if another\n"
           "        builder context is currently open")

      .def("get_global_var", &IRBuilder::GetGlobalVar, nb::arg("func_name"),
           "Get a GlobalVar for a declared function.\n\n"
           "Retrieves a GlobalVar that was previously declared with declare_function.\n\n"
           "Args:\n"
           "    func_name: Function name\n\n"
           "Returns:\n"
           "    GlobalVar: GlobalVar for the function\n\n"
           "Raises:\n"
           "    ValueError: If not inside a program context or if another\n"
           "        builder context is currently open\n"
           "    RuntimeError: If the function has not been declared")

      .def("add_function", &IRBuilder::AddFunction, nb::arg("func"),
           "Add a completed function to the current program.\n\n"
           "The function must have been previously declared with declare_function.\n\n"
           "Args:\n"
           "    func: Completed function to add\n\n"
           "Raises:\n"
           "    ValueError: If not inside a program context or if another\n"
           "        builder context is currently open")

      .def("end_program", &IRBuilder::EndProgram, nb::arg("end_span"),
           "End building a program.\n\n"
           "Finalizes the program and returns it.\n\n"
           "Args:\n"
           "    end_span: Source location for end of program\n\n"
           "Returns:\n"
           "    Program: The built program\n\n"
           "Raises:\n"
           "    ValueError: If the current context is not the program")

      .def("get_function_return_types", &IRBuilder::GetFunctionReturnTypes, nb::arg("gvar"),
           "Get return types for a function by its GlobalVar.\n\n"
           "Returns the return types for a function if it has been added to the program.\n"
           "Returns empty list if not inside a program or function not yet added.\n\n"
           "Args:\n"
           "    gvar: GlobalVar for the function\n\n"
           "Returns:\n"
           "    List[Type]: Vector of return types");
}

}  // namespace python
}  // namespace pypto
