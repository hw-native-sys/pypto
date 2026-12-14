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

#include <cassert>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/core/dtype.h"
#include "pypto/core/error.h"
#include "pypto/core/logging.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/kind_traits.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/memref.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/transforms/utils/attrs.h"
#include "pypto/ir/type.h"
#include "src/codegen/pto/pto_tile_storage_plan.h"
#include "src/ir/transforms/memory_reuse/internal.h"

namespace {
namespace ir = pypto::ir;
using pypto::DataType;
using pypto::codegen::PlanTileAllocSpec;
using pypto::codegen::PrepareTileStorage;
using AddrKind = pypto::codegen::TileAllocSpec::AddrKind;
const ir::Span span("storage.py", 12, 1);

ir::ExprPtr Index(int64_t value) { return std::make_shared<ir::ConstInt>(value, DataType::INDEX, span); }

ir::VarPtr Var(const std::string& name, const ir::TypePtr& type) {
  return std::make_shared<ir::Var>(name, type, span);
}

ir::MemRefPtr Storage(const std::string& name) {
  return std::make_shared<ir::MemRef>(Var(name, ir::GetPtrType()), 0, 128, span);
}

ir::TileTypePtr Tile(const ir::MemRefPtr& storage, ir::TileView view = {},
                     const std::vector<int64_t>& shape = {32}) {
  return std::make_shared<ir::TileType>(shape, DataType::FP32, storage, view, ir::MemorySpace::Vec);
}

ir::CallPtr Call(const std::string& name, const ir::TypePtr& type, std::vector<ir::ExprPtr> args = {}) {
  return std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(name), std::move(args), type, span);
}

ir::StmtPtr Assign(const ir::VarPtr& var, const ir::ExprPtr& value) {
  return std::make_shared<ir::AssignStmt>(var, value, span);
}

ir::Function Function(std::vector<ir::StmtPtr> stmts, const std::vector<ir::VarPtr>& params = {}) {
  return ir::Function("kernel", params,
                      std::vector<ir::ParamDirection>(params.size(), ir::ParamDirection::In), {},
                      std::make_shared<ir::SeqStmts>(std::move(stmts), span), span);
}

void CheckSelectionJoinBarrier() {
  const auto storage = Storage("selection");
  const auto type = Tile(storage, {}, {4, 8});
  const auto current = Var("current", type);
  const auto reset = Var("reset", type);
  const auto result = Var("result", type);
  const auto predicate = Var("choose_reset", std::make_shared<ir::ScalarType>(DataType::BOOL));
  const auto selected_slot = Var("selected_slot", std::make_shared<ir::ScalarType>(DataType::INDEX));
  const auto then_body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{},
                                                               std::vector<ir::ExprPtr>{reset}, span);
  const auto else_body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{},
                                                               std::vector<ir::ExprPtr>{current}, span);
  const auto selection =
      std::make_shared<ir::IfStmt>(predicate, then_body, else_body, std::vector<ir::VarPtr>{result}, span);

  const auto check = [&](uint64_t slots, bool event_sync, bool needs_barrier) {
    const auto offset = slots == 1 ? Index(0) : selected_slot;
    const auto slot_index = slots == 1 ? std::nullopt : std::optional<ir::ExprPtr>{selected_slot};
    const auto window =
        std::make_shared<ir::MemRef>(storage->base_, offset, storage->size_, span, false, slots, slot_index);
    const auto descriptor = Var("result", Tile(window, {}, {4, 8}));
    ir::memory_reuse::StorageSelectionPlan plan;
    plan.tiles.emplace(result.get(), descriptor);
    plan.indices = {
        {result.get(), selected_slot}, {current.get(), Index(0)}, {reset.get(), Index(slots - 1)}};
    plan.use_event_sync_for_static_slots = event_sync;
    const auto rewritten = ir::As<ir::SeqStmts>(ir::memory_reuse::MaterializeStorageSelections(
        selection, {current, reset, predicate}, std::move(plan)));
    assert(rewritten && rewritten->stmts_.size() == (needs_barrier ? 3 : 2));
    assert(ir::As<ir::IfStmt>(rewritten->stmts_.front())->return_vars_.front() == selected_slot);
    assert(ir::As<ir::AssignStmt>(rewritten->stmts_.back())->var_ == descriptor);
    if (needs_barrier) {
      const auto barrier = ir::As<ir::EvalStmt>(rewritten->stmts_[1]);
      assert(barrier && ir::IsOp(ir::As<ir::Call>(barrier->expr_), "system.bar_all"));
    }
  };
  // Only a static window under automatic event synchronization has the
  // address provenance needed to leave the entire join to InsertSync.
  check(1, true, false);
  check(2, true, true);
  check(1, false, true);
}

void CheckGroupsAndPhi() {
  const auto storage = Storage("shared");
  auto length = Var("length", std::make_shared<ir::ScalarType>(DataType::INT32));
  ir::TileView view;
  view.valid_shape = {length};
  auto tile = Tile(storage, view);
  auto loaded = Var("loaded", tile);
  ir::TileView padded_view;
  padded_view.pad = ir::PadValue::zero;
  auto same_window = std::make_shared<ir::MemRef>(storage->base_, 0, storage->size_, span);
  auto padded = Var("padded", Tile(same_window, padded_view));
  auto result = Var("result", tile);
  auto then_body = std::make_shared<ir::ControlFlowBody>(
      std::vector<ir::StmtPtr>{Assign(padded, Call("tile.fillpad", padded->GetType(), {loaded}))},
      std::vector<ir::ExprPtr>{padded}, span);
  auto else_body = std::make_shared<ir::ControlFlowBody>(std::vector<ir::StmtPtr>{},
                                                         std::vector<ir::ExprPtr>{loaded}, span);
  auto branch = std::make_shared<ir::IfStmt>(std::make_shared<ir::ConstBool>(true, span), then_body,
                                             else_body, std::vector<ir::VarPtr>{result}, span);
  auto next_window = std::make_shared<ir::MemRef>(storage->base_, 128, storage->size_, span);
  auto sibling = Var("sibling", Tile(next_window));
  auto func = Function({Assign(loaded, Call("tile.create", tile)), branch,
                        Assign(sibling, Call("tile.create", sibling->GetType()))},
                       {length});
  const auto plan = PrepareTileStorage(func, false);
  assert(plan.tile_var_allocs.size() == 3 && plan.tile_var_allocs[0].var == loaded &&
         plan.tile_var_allocs[1].var == padded && plan.tile_var_allocs[2].var == sibling);
  const auto key = pypto::codegen::MemRefIdentityKey(same_window);
  assert(plan.storage_groups.size() == 2 && plan.IsMixedTypeIdentity(key));
  assert(plan.FindTileVarAlloc(sibling.get())->storage_group_index == 1);
  assert(!plan.IsMixedTypeIdentity(pypto::codegen::MemRefIdentityKey(next_window)));
  assert(plan.FindStorageGroup(key)->representative_var == loaded);
  assert(plan.FindStorageGroup(key)->canonical_type_str == plan.tile_var_allocs[0].alloc_spec.type_str);
  assert(plan.FindTileVarAlloc(padded.get())->storage_group_index == 0);
  assert(plan.FindTileVarAlloc(result.get()) == nullptr);
  assert(plan.var_to_memref.at(padded.get()) == storage->base_.get());
  const auto& merged = plan.memref_to_tile_type.at(storage->base_.get())->tile_view_;
  assert(merged.has_value() && merged->pad == ir::PadValue::zero && merged->valid_shape.front() == length);
  const auto& phi = plan.if_return_tile_allocs.at(result.get());
  assert(phi.has_dynamic_valid_shape && phi.logical_spec.addr_kind == AddrKind::kNone);
  assert(!phi.logical_spec.extents_validated && !phi.head_alloc_spec.extents_validated);
  const auto row = ir::As<ir::ConstInt>(phi.logical_spec.valid_row_expr);
  assert(row && row->value_ == 1 && row->dtype() == DataType::INDEX);
  assert(phi.logical_spec.valid_col_expr == length);
  // A planned slot view can encode an extent in the type itself.
  auto slot_type = phi.logical_spec.type_str;
  slot_type.replace(slot_type.find("v_row=?"), 7, "v_row=1");
  const auto slot_view = phi.logical_spec.WithTypeString(slot_type);
  assert(!slot_view.valid_row_expr && slot_view.valid_col_expr == length);
  assert(ir::As<ir::ConstInt>(phi.head_alloc_spec.valid_col_expr)->value_ == 32);
  assert(plan.Dump().find("group 0 representative=loaded mixed=true") != std::string::npos);
  assert(plan.Dump() == PrepareTileStorage(func, false).Dump());

  const auto addressed = PrepareTileStorage(func, true, {{result.get(), loaded}});
  assert(addressed.storage_groups.empty() && !addressed.FindStorageGroup(key));
  assert(addressed.FindTileVarAlloc(loaded.get()) != addressed.FindTileVarAlloc(padded.get()));
  const auto& alloc = addressed.FindTileVarAlloc(loaded.get())->alloc_spec;
  assert(alloc.addr_kind == AddrKind::kMemRefByteOffset && alloc.byte_offset_expr == storage->byte_offset_);
  const auto& addressed_phi = addressed.if_return_tile_allocs.at(result.get());
  assert(!addressed_phi.logical_spec.extents_validated && !addressed_phi.head_alloc_spec.extents_validated);
  const auto& mx = addressed_phi.logical_spec;
  assert(mx.addr_kind == AddrKind::kMxScaleDerived && mx.mx_payload_var == loaded && !mx.byte_offset_expr);
}

void CheckBodyFacts() {
  auto param_storage = Storage("ub");
  auto param_tile = Tile(param_storage);
  auto param = Var("param", param_tile);
  auto alias = Var("alias", param_tile);
  auto workspace =
      Var("workspace", std::make_shared<ir::TensorType>(std::vector<ir::ExprPtr>{Index(1)}, DataType::INT64));
  auto slots = std::make_shared<ir::MemRef>(Var("slots", ir::GetPtrType()), 0, 128, span, false, 2, Index(0));
  auto slot = Var("slot", Tile(slots));
  auto create = std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp("tile.create"),
                                           std::vector<ir::ExprPtr>{}, slot->GetType(), span);
  create->attrs_.emplace_back(ir::kSoftwarePipelineSlotsAttr, true);
  // An iter_arg contributes its initial value's storage, never its own base.
  auto carry_storage = Storage("carry");
  auto carry = std::make_shared<ir::IterArg>("carry", Tile(carry_storage), param, span);
  auto update = Call("tile.set_validshape", param_tile, {param, Index(0), Index(32)});
  auto func = Function(
      {Assign(slot, create), Assign(alias, update), std::make_shared<ir::EvalStmt>(carry, span),
       std::make_shared<ir::EvalStmt>(Call("system.set_ffts", ir::GetUnknownType(), {workspace}), span)},
      {workspace, param});
  auto plan = PrepareTileStorage(func, true);
  assert(plan.IsParameterBackedBase(param_storage->base_.get()));
  const auto& param_spec = plan.param_tile_allocs.at(param.get());
  assert(!param_spec.extents_validated && param_spec.addr_kind == AddrKind::kNone);
  assert(plan.FindTileVarAlloc(alias.get())->is_parameter_backed);
  assert(!plan.FindTileVarAlloc(alias.get())->alloc_spec.extents_validated);
  assert(plan.ffts_workspace_vars.count(workspace.get()) == 1 && plan.has_software_pipeline_slots);
  assert(plan.valid_shape_update_emptiness.at(DataType::FP32.Code()) == true);
  assert(!plan.memref_to_tile_type.count(carry_storage->base_.get()));
  assert(!plan.FindTileVarAlloc(slot.get())->alloc_spec.extents_validated);

  // A scale derived from a payload still needs an ordinary addressed
  // descriptor even if its MemRef selects a slot.
  const auto mx_plan = PrepareTileStorage(func, true, {{slot.get(), param}});
  const auto& scale = mx_plan.FindTileVarAlloc(slot.get())->alloc_spec;
  assert(!scale.extents_validated && scale.addr_kind == AddrKind::kMxScaleDerived);
  assert(scale.mx_payload_var == param && !scale.byte_offset_expr);
}

void CheckValidation() {
  auto storage = Storage("bad");
  ir::TileView boxed;
  boxed.slayout = ir::TileLayout::row_major;
  auto bad_box = Tile(storage, boxed, {16, 3});
  try {
    PlanTileAllocSpec(bad_box, true, false, nullptr, &span);
    assert(false && "a partial fractal box must be rejected");
  } catch (const pypto::ValueError& error) {
    assert(std::string(error.what()).find("fractal boxes") != std::string::npos);
  }

  // A non-first member can describe an unallocatable view of legal backing.
  auto backing = Var("backing", Tile(storage));
  auto alias = Var("alias", bad_box);
  auto func = Function({Assign(backing, Call("tile.create", backing->GetType())), Assign(alias, backing)});
  auto shared = PrepareTileStorage(func, false);
  assert(!shared.tile_var_allocs.front().alloc_spec.extents_validated);
  const auto& deferred = shared.FindTileVarAlloc(alias.get())->alloc_spec;
  assert(!deferred.extents_validated);
  try {
    deferred.CheckDeferredExtents(&span);
    assert(false && "a fallback allocation must validate its physical extents");
  } catch (const pypto::ValueError& error) {
    assert(std::string(error.what()).find("fractal boxes") != std::string::npos);
  }

  // Flat alignment warns at emission even for a tile with its own backing.
  auto flat = Tile(storage, {}, {2, 3});
  auto flat_var = Var("flat", flat);
  pypto::LoggerManager::SetThreadLevel(pypto::LogLevel::WARN);
  auto log = pypto::LoggerManager::LineLoggerRegister("flat-extents");
  const auto flat_plan = PrepareTileStorage(Function({Assign(flat_var, Call("tile.create", flat))}), true);
  const auto& flat_spec = flat_plan.FindTileVarAlloc(flat_var.get())->alloc_spec;
  assert(!flat_spec.extents_validated);
  assert(log->empty());
  flat_spec.CheckDeferredExtents(&span);
  assert(log->size() == 1 && log->front().find("[FlatTileExtents]") != std::string::npos &&
         log->front().find("storage.py") != std::string::npos);
  const auto immediate = PlanTileAllocSpec(flat, true, false, nullptr, &span);
  assert(immediate.extents_validated && log->size() == 2);
  immediate.CheckDeferredExtents(&span);
  assert(log->size() == 2);
  pypto::LoggerManager::LineLoggerUnregister("flat-extents");
  pypto::LoggerManager::ClearThreadLevel();
}
}  // namespace

int main() {
  try {
    CheckSelectionJoinBarrier();
    CheckGroupsAndPhi();
    CheckBodyFacts();
    CheckValidation();
  } catch (const std::exception& error) {
    std::cerr << "Tile storage plan test failed: " << error.what() << '\n';
    return 1;
  }
}
