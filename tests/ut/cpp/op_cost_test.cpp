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

#include "pypto/backend/common/op_cost.h"

#include <algorithm>
#include <any>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "pypto/backend/ascend/910/backend_910.h"
#include "pypto/backend/ascend/950/backend_950.h"
#include "pypto/backend/ascend/ascend_l0_spec.h"
#include "pypto/backend/common/backend.h"
#include "pypto/core/dtype.h"
#include "pypto/ir/expr.h"
#include "pypto/ir/function.h"
#include "pypto/ir/memory_space.h"
#include "pypto/ir/op_registry.h"
#include "pypto/ir/pipe.h"
#include "pypto/ir/scalar_expr.h"
#include "pypto/ir/span.h"
#include "pypto/ir/stmt.h"
#include "pypto/ir/type.h"

namespace {

namespace ir = pypto::ir;
namespace backend = pypto::backend;
using ir::MemorySpace;
using ir::PipeType;
using pypto::DataType;
using Model = backend::AscendL0CostModel;
using Target = Model::DrainTarget;
using VectorOp = Model::VectorOp;
using backend::EstimateOpCost;

const auto kSpan = ir::Span::unknown();

class GenericBackend : public backend::Backend {
 public:
  [[nodiscard]] std::string GetTypeName() const override { return "generic"; }
  [[nodiscard]] std::string GetArchFamily() const override { return "generic"; }
};

ir::ExprPtr Dim(int64_t value) { return std::make_shared<ir::ConstInt>(value, DataType::INDEX, kSpan); }

ir::ExprPtr Pair(int64_t row, int64_t col) {
  return std::make_shared<ir::MakeTuple>(std::vector<ir::ExprPtr>{Dim(row), Dim(col)}, kSpan);
}

ir::VarPtr Var(const std::string& name, const ir::TypePtr& type) {
  return std::make_shared<ir::Var>(name, type, kSpan);
}

ir::TileTypePtr Tile(MemorySpace space, const std::vector<int64_t>& shape, DataType dtype,
                     std::vector<ir::ExprPtr> valid = {}) {
  ir::TileView view;
  view.valid_shape = std::move(valid);
  return std::make_shared<ir::TileType>(shape, dtype, std::nullopt, view, space);
}

ir::VarPtr Tensor(const std::vector<int64_t>& shape, const ir::TensorView& view = {}) {
  return Var("gm", std::make_shared<ir::TensorType>(shape, DataType::FP32, std::nullopt, view));
}

ir::CallPtr Call(const std::string& name, const ir::TypePtr& result, std::vector<ir::ExprPtr> args,
                 std::vector<std::pair<std::string, std::any>> kwargs = {}) {
  return std::make_shared<ir::Call>(ir::OpRegistry::GetInstance().GetOp(name), std::move(args),
                                    std::move(kwargs), result, kSpan);
}

void Check(backend::OpCostEstimate value, PipeType pipe, std::optional<double> cycles) {
  assert(value.pipe == pipe);
  assert(cycles && value.cycles && std::abs(*value.cycles - *cycles) < 1e-6);
}

void TestTransfers(const backend::Backend& bk, const Model& model, bool a5) {
  const auto gm = Tensor({64, 64});
  const auto offset = Pair(0, 0);
  const auto tail = Tile(MemorySpace::Vec, {64, 64}, DataType::FP32, {Dim(48), Dim(64)});
  const auto load = Call("tile.load", tail, {gm, offset, Pair(64, 64)});
  Check(EstimateOpCost(load, bk), PipeType::MTE2,
        model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Vec, 48ULL * 64 * 4, 48));
  const auto empty = Tile(MemorySpace::Vec, {64, 64}, DataType::FP32, {Dim(0), Dim(64)});
  Check(EstimateOpCost(Call("tile.load", empty, {gm, offset, Pair(64, 64)}), bk), PipeType::MTE2, 0);

  // The slice looks dense in logical coordinates but retains its parent's pitch.
  const auto dense = Tensor({256, 8});
  const auto parent = Tensor({256, 32});
  const auto view = Tensor({256, 8}, ir::TensorView(std::vector<int64_t>{32, 1}, ir::TensorLayout::ND));
  const auto tile = Tile(MemorySpace::Vec, {256, 8}, DataType::FP32);
  const auto data = Var("data", tile);
  for (const auto& origin : {dense, parent, view}) {
    const uint64_t pitch = origin == dense ? 32 : 128;
    const auto read = Call("tile.load", tile, {origin, offset, Pair(256, 8)});
    const auto write = Call("tile.store", origin->GetType(), {data, offset, origin});
    Check(EstimateOpCost(read, bk), PipeType::MTE2,
          model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Vec, 8192, 256, pitch));
    Check(EstimateOpCost(write, bk), PipeType::MTE3,
          model.GmTransferCycles(MemorySpace::Vec, MemorySpace::DDR, 8192, 256, pitch));
  }
  for (bool reading : {true, false}) {
    const auto from = reading ? MemorySpace::DDR : MemorySpace::Vec;
    const auto to = reading ? MemorySpace::Vec : MemorySpace::DDR;
    const auto contiguous = model.GmTransferCycles(from, to, 8192, 256);
    assert(model.GmTransferCycles(from, to, 8192, 256, 32) == contiguous);
    const auto strided = model.GmTransferCycles(from, to, 8192, 256, 128);
    assert(contiguous && strided);
    const double extra = reading ? 256.0 * 4 / 3 - 160 : 336.0;
    assert(std::abs(*strided - *contiguous - (a5 ? extra : 0)) < 1e-6);
  }

  const auto subwindow =
      Call("tile.gather_row", tail, {Var("dst", tail), gm, offset, offset, Pair(16, 32), Pair(12, 16)});
  Check(EstimateOpCost(subwindow, bk), PipeType::MTE2,
        model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Vec, 12ULL * 16 * 4, 12, 64ULL * 4));

  const auto mat = Var("mat", Tile(MemorySpace::Mat, {64, 128}, DataType::FP16));
  for (auto space : {MemorySpace::Left, MemorySpace::Right}) {
    const auto dst = Tile(space, {64, 128}, DataType::FP16);
    Check(EstimateOpCost(Call("tile.move", dst, {mat}), bk), PipeType::MTE1,
          model.MoveCycles(space, 64 * 128 * 2));
  }
  const auto acc = Var("acc", Tile(MemorySpace::Acc, {64, 64}, DataType::FP32, {Dim(48), Dim(48)}));
  ir::TensorView nz;
  nz.layout = ir::TensorLayout::NZ;
  const auto blocked = Tensor({64, 64}, nz);
  for (const auto& dest : {gm, blocked}) {
    const auto store = Call("tile.store", dest->GetType(), {acc, offset, dest});
    Check(EstimateOpCost(store, bk), PipeType::FIX,
          model.DrainCycles(48, 48, 4, dest == gm ? Target::Nd : Target::Nz));
  }
  const auto local = Tile(MemorySpace::Mat, {64, 64}, DataType::FP32);
  Check(EstimateOpCost(Call("tile.move", local, {acc}), bk), PipeType::FIX,
        model.DrainCycles(48, 48, 4, Target::Mat));
  const auto narrow = Tile(MemorySpace::Mat, {16, 32}, DataType::FP16);
  const auto extract = Call("tile.extract", narrow, {acc, Dim(16), Dim(0), Pair(16, 32)},
                            {{"target_memory", MemorySpace::Mat}, {"dtype", DataType::FP16}});
  Check(EstimateOpCost(extract, bk), PipeType::FIX, model.DrainCycles(16, 32, 4, Target::Mat));
  assert(!EstimateOpCost(Call("tile.move", acc->GetType(), {acc}), bk).cycles);
}

void TestMatrix(const backend::Backend& bk, const Model& model) {
  const auto lhs = Var("a", Tile(MemorySpace::Left, {128, 64}, DataType::FP16));
  const auto rhs = Var("b", Tile(MemorySpace::Right, {64, 128}, DataType::FP16));
  const auto acc = Var("acc", Tile(MemorySpace::Acc, {128, 128}, DataType::FP32));
  const auto plain = Call("tile.matmul", acc->GetType(), {lhs, rhs});
  const auto add = Call("tile.matmul_acc", acc->GetType(), {acc, lhs, rhs});
  const auto init = Var("init", std::make_shared<ir::ScalarType>(DataType::BOOL));
  const auto dynamic = Call("tile.matmul_acc", acc->GetType(), {acc, lhs, rhs, init});
  Check(EstimateOpCost(plain, bk), PipeType::M, model.MadCycles(128, 64, 128, 16, true));
  Check(EstimateOpCost(add, bk), PipeType::M, model.MadCycles(128, 64, 128, 16, false));
  for (bool first : {true, false}) {
    const auto flag = std::make_shared<ir::ConstBool>(first, kSpan);
    const auto constant = Call("tile.matmul_acc", acc->GetType(), {acc, lhs, rhs, flag});
    const auto cycles = model.MadCycles(128, 64, 128, 16, first);
    Check(EstimateOpCost(constant, bk, !first), PipeType::M, cycles);
    Check(EstimateOpCost(dynamic, bk, first), PipeType::M, cycles);
  }
  // Both device calibrations currently charge the same startup in both modes.
  Check(EstimateOpCost(dynamic, bk), PipeType::M, model.MadCycles(128, 64, 128, 16));

  const auto batch_l = Var("ba", Tile(MemorySpace::Left, {2, 32, 64}, DataType::FP16));
  const auto batch_r = Var("bb", Tile(MemorySpace::Right, {2, 64, 48}, DataType::FP16));
  const auto batch = Tile(MemorySpace::Acc, {2, 32, 48}, DataType::FP32);
  Check(EstimateOpCost(Call("tile.batch_matmul", batch, {batch_l, batch_r}), bk), PipeType::M,
        2 * model.MadCycles(32, 64, 48, 16));
}

void TestMxCost(const backend::Backend& bk, const Model& model, bool a5) {
  // In the implicit L0 layouts the contiguous dimension is M for Left
  // and N for Right. FP4 byte carriers each hold two logical values.
  const auto operand = [](const std::string& name, MemorySpace space, const std::vector<int64_t>& shape,
                          DataType dtype) {
    return Var(name, std::make_shared<ir::TileType>(shape, dtype, std::nullopt, std::nullopt, space));
  };
  const auto lhs = operand("left", MemorySpace::Left, {16, 128}, DataType::FP4E2M1X2);
  const auto rhs = operand("right", MemorySpace::Right, {128, 32}, DataType::FP4E2M1X2);
  const auto scale_a = operand("sa", MemorySpace::LeftScale, {32, 4}, DataType::FP8E8M0);
  const auto scale_b = operand("sb", MemorySpace::RightScale, {4, 64}, DataType::FP8E8M0);
  const auto acc = Tile(MemorySpace::Acc, {32, 64}, DataType::FP32);
  const auto product = Call("tile.matmul_mx", acc, {lhs, scale_a, rhs, scale_b});
  if (a5) {
    Check(EstimateOpCost(product, bk), PipeType::M, model.MadCycles(32, 128, 64, 4, true));
  } else {
    assert(!EstimateOpCost(product, bk).cycles);
  }
}

void TestVector(const backend::Backend& bk, const Model& model) {
  const auto full = Tile(MemorySpace::Vec, {64, 64}, DataType::FP32);
  const auto v = Var("v", full);
  const auto add = Call("tile.add", full, {v, v});
  Check(EstimateOpCost(add, bk), PipeType::V,
        model.VectorCycles(VectorOp::Elementwise, 64, 64, DataType::FP32));
  Check(EstimateOpCost(Call("tile.exp", full, {v}), bk), PipeType::V,
        model.VectorCycles(VectorOp::Special, 64, 64, DataType::FP32));
  const auto reduced = Tile(MemorySpace::Vec, {64, 1}, DataType::FP32);
  Check(EstimateOpCost(Call("tile.row_sum", reduced, {v, Var("tmp", full)}), bk), PipeType::V,
        model.VectorCycles(VectorOp::Reduction, 64, 64, DataType::FP32));
  const auto i8 = Tile(MemorySpace::Vec, {64, 64}, DataType::INT8);
  const auto narrow = Var("narrow", i8);
  Check(EstimateOpCost(Call("tile.add", i8, {narrow, narrow}), bk), PipeType::V,
        model.VectorCycles(VectorOp::Elementwise, 64, 32, DataType::FP16));
  const auto bytes = Tile(MemorySpace::Vec, {256, 1}, DataType::INT8);
  const auto col = Var("col", bytes);
  Check(EstimateOpCost(Call("tile.add", bytes, {col, col}), bk), PipeType::V,
        model.VectorCycles(VectorOp::Elementwise, 256, 1, DataType::INT8));
  Check(EstimateOpCost(Call("tile.cast", i8, {v}), bk), PipeType::V,
        model.VectorCycles(VectorOp::Elementwise, 64, 64, DataType::FP32));
  const auto source = Var("slice", Tile(MemorySpace::Vec, {16, 64}, DataType::FP32));
  const auto extract = Call("tile.extract", source->GetType(), {v, Dim(0), Dim(0), Pair(16, 64)});
  Check(EstimateOpCost(extract, bk), PipeType::V,
        model.VectorCycles(VectorOp::Elementwise, 16, 64, DataType::FP32));
  Check(EstimateOpCost(Call("tile.assemble", full, {v, source, Pair(0, 0)}), bk), PipeType::V,
        model.VectorCycles(VectorOp::Elementwise, 16, 64, DataType::FP32));

  const auto dyn = Var("height", std::make_shared<ir::ScalarType>(DataType::INDEX));
  // Only the dynamic axis falls back to its physical extent. Retain the known width.
  const auto tail = Tile(MemorySpace::Vec, {64, 64}, DataType::FP32, {dyn, Dim(32)});
  const auto partial = Var("partial", tail);
  Check(EstimateOpCost(Call("tile.add", tail, {partial, partial}), bk), PipeType::V,
        model.VectorCycles(VectorOp::Elementwise, 64, 32, DataType::FP32));
  const auto unknown = std::make_shared<ir::TileType>(std::vector<ir::ExprPtr>{dyn, Dim(32)}, DataType::FP32,
                                                      std::nullopt, std::nullopt, MemorySpace::Vec);
  const auto x = Var("x", unknown);
  const auto unpriced = EstimateOpCost(Call("tile.add", unknown, {x, x}), bk);
  assert(unpriced.pipe == PipeType::V && !unpriced.cycles);

  const auto fill = Call("tile.fillpad", full, {partial}, {{"pad_value", ir::PadValue::zero}});
  assert(backend::EstimateInPlaceCopySavings(fill, bk) ==
         model.VectorCycles(VectorOp::Elementwise, 64, 32, DataType::FP32));
  const auto check_fill = [&](int64_t rows, int64_t cols) {
    const auto src = Var("src", Tile(MemorySpace::Vec, {64, 64}, DataType::FP32, {Dim(rows), Dim(cols)}));
    const auto copy = Call("tile.fillpad", full, {src});
    const auto inplace = Call("tile.fillpad_inplace", full, {src});
    const auto price = [&](int64_t h, int64_t w) {
      const auto work = model.VectorCycles(VectorOp::Elementwise, h, w, DataType::FP32);
      assert(work);
      return *work;
    };
    const auto padding = price(rows, 64 - cols) + price(64 - rows, 64);
    const auto savings = price(rows, cols);
    Check(EstimateOpCost(copy, bk), PipeType::V, savings + padding);
    Check(EstimateOpCost(inplace, bk), PipeType::V, padding);
    assert(backend::EstimateInPlaceCopySavings(copy, bk) == savings);
    assert(backend::EstimateInPlaceCopySavings(inplace, bk) == 0);
  };
  check_fill(64, 32);
  check_fill(48, 64);
  check_fill(48, 32);
  check_fill(64, 64);
  check_fill(0, 64);
  assert(backend::EstimateInPlaceCopySavings(add, bk) == 0);
  assert(!backend::EstimateInPlaceCopySavings(Call("tile.fillpad", full, {x}), bk));
}

void TestControlAndPeers(const backend::Backend& bk, const Model& model, bool a5) {
  const auto tile = Tile(MemorySpace::Vec, {64, 64}, DataType::FP32);
  const auto v = Var("v", tile);
  const auto acc = Var("acc", Tile(MemorySpace::Acc, {64, 64}, DataType::FP32));
  const auto none = ir::GetUnknownType();
  for (const auto& meta : {Call("tile.create", tile, {Pair(64, 64)}),
                           Call("tile.reshape", tile, {v, Pair(64, 64)}), Call("system.bar_all", none, {}),
                           Call("system.syncall", none, {}, {{"mode", std::string("hard")}})}) {
    const auto cost = EstimateOpCost(meta, bk);
    assert(!cost.pipe && cost.cycles == 0);
  }
  assert(
      !EstimateOpCost(Call("system.syncall", none, {Tensor({64, 64})}, {{"mode", std::string("soft")}}), bk)
           .cycles);
  const auto scalar = std::make_shared<ir::ScalarType>(DataType::FP32);
  const auto read = EstimateOpCost(Call("tile.read", scalar, {v, Pair(0, 0)}), bk);
  assert(read.pipe == PipeType::S && !read.cycles);
  Check(EstimateOpCost(Call("tile.tpush_to_aiv", none, {acc}), bk), PipeType::FIX,
        model.DrainCycles(64, 64, 4, a5 ? Target::Mat : Target::Nd));
  const auto pop = EstimateOpCost(Call("tile.tpop_from_aic", tile, {}), bk);
  const auto push = EstimateOpCost(Call("tile.tpush_to_aic", none, {v}), bk);
  if (a5) {
    // Neither direction on A5 issues a GM access for an on-chip ring.
    assert(!pop.pipe && pop.cycles == 0);
    assert(push.pipe == PipeType::MTE3 && !push.cycles);
  } else {
    Check(pop, PipeType::MTE2, model.GmTransferCycles(MemorySpace::DDR, MemorySpace::Vec, 16384, 64));
    Check(push, PipeType::MTE3, model.GmTransferCycles(MemorySpace::Vec, MemorySpace::DDR, 16384, 64));
  }
  assert(!EstimateOpCost(Call("tile.tpop_from_aic", none, {}), bk).cycles);

  const auto body = std::make_shared<ir::SeqStmts>(std::vector<ir::StmtPtr>{}, kSpan);
  const auto fn =
      std::make_shared<ir::Function>("vf", std::vector<ir::VarPtr>{Var("x", tile), Var("y", tile)},
                                     std::vector<ir::ParamDirection>(2, ir::ParamDirection::In),
                                     std::vector<ir::TypePtr>{}, body, kSpan, ir::FunctionType::VF);
  const auto vf =
      std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("vf"), std::vector<ir::ExprPtr>{v, v},
                                 std::vector<std::pair<std::string, std::any>>{}, none, kSpan);
  assert(!EstimateOpCost(vf, bk).cycles);
  const auto named_like_op =
      std::make_shared<ir::Call>(std::make_shared<ir::GlobalVar>("tile.add"), std::vector<ir::ExprPtr>{v, v},
                                 std::vector<std::pair<std::string, std::any>>{}, tile, kSpan);
  assert(!EstimateOpCost(named_like_op, bk).cycles);
  assert(!backend::EstimateFunctionCallCost(named_like_op, fn, bk).cycles);
  const auto traffic = backend::EstimateFunctionCallCost(vf, fn, bk);
  if (a5) {
    Check(traffic, PipeType::V, model.VectorCycles(VectorOp::Elementwise, 64, 64, DataType::FP32));
  } else {
    assert(!traffic.cycles);
  }
  assert(!EstimateOpCost(Call("tile.add", tile, {v, v}), GenericBackend{}).cycles);
}

void TestDirectPeerWindows(const backend::Backend& bk, const Model& model) {
  const auto& registry = ir::OpRegistry::GetInstance();
  const auto acc = Var("acc", std::make_shared<ir::TileType>(std::vector<int64_t>{64, 64}, DataType::FP32,
                                                             std::nullopt, std::nullopt, MemorySpace::Acc));
  const auto small = Var("small", Tile(MemorySpace::Vec, {32, 32}, DataType::FP16));
  const auto large = Var("large", Tile(MemorySpace::Vec, {96, 128}, DataType::FP16));
  const auto half = Var("lane", Tile(MemorySpace::Vec, {64, 32}, DataType::FP32));
  const auto zero = Pair(0, 0);
  const std::vector<std::pair<std::string, std::any>> single{{"split", 0}, {"aiv_subblockid", 1}};
  const auto whole = model.DrainCycles(64, 64, 4, Target::Mat);
  const auto window = model.DrainCycles(32, 32, 4, Target::Mat);

  // TINSERT writes the source into a larger mailbox. Dual-lane TEXTRACT
  // distributes the full source across two mailboxes in a single issue.
  const auto scale = Var("scale", std::make_shared<ir::ScalarType>(DataType::FP32));
  const auto insert =
      registry.Create("tile.tpush_to_aiv_direct", {acc, large, Pair(16, 32), scale}, single, kSpan);
  const auto dual =
      registry.Create("tile.tpush_to_aiv_direct", {acc, half, zero, zero}, {{"split", 2}}, kSpan);
  Check(EstimateOpCost(insert, bk), PipeType::FIX, whole);
  Check(EstimateOpCost(dual, bk), PipeType::FIX, whole);

  // Single-lane TEXTRACT reads the destination extent at the accumulator width.
  const auto extract =
      registry.Create("tile.tpush_to_aiv_direct", {acc, small, zero, Pair(16, 16)}, single, kSpan);
  const auto scaled =
      registry.Create("tile.tpush_to_aiv_direct", {acc, small, zero, Pair(16, 16), scale}, single, kSpan);
  Check(EstimateOpCost(extract, bk), PipeType::FIX, window);
  Check(EstimateOpCost(scaled, bk), PipeType::FIX, window);
}

void TestTiledCost(const Model& model) {
  // Four outputs per reduction, three K blocks (32, 32, 16) per output.
  // Stream both panels, then charge the four different exposed store windows once.
  Model::MatmulPlan plan{{80, 96, 80}, {64, 64, 32}, 2,     2,   4, 2, Model::PanelReuse::StreamBoth,
                         Target::Nd,   false,        false, true};
  const auto price = model.EstimateMatmul(plan);
  const double load = 4 * (model.MoveCycles(MemorySpace::Left, 2 * 80 * 80, 6) +
                           model.MoveCycles(MemorySpace::Right, 2 * 80 * 96, 6));
  const auto mad = 8 * (2 * model.MadCycles(64, 32, 64, 16) + model.MadCycles(64, 16, 64, 16));
  const auto compute = std::max(load, static_cast<double>(mad));
  const auto drain = [&](int64_t m, int64_t n) { return model.DrainCycles(m, n, 4, Target::Nd); };
  const auto exposed = drain(64, 64) + drain(16, 64) + drain(64, 32) + drain(16, 32);
  assert(price.cycles == std::llround(compute + exposed));
  assert(price.load_cycles == load);
  assert(price.traffic_bytes == 4LL * (2 * 80 * 80 + 2 * 80 * 96) + 4LL * 80 * 96);
  assert(price.padded_compute == 2LL * 128 * 128 * 96);

  // A legal double-buffered grid has full K and two complete inner tiles.
  Model::MatmulPlan grid{{128, 128, 64}, {64, 64, 64}, 2,    2,   4, 1, Model::PanelReuse::HoldLeft,
                         Target::Nd,     false,        true, true};
  const auto left = model.MoveCycles(MemorySpace::Left, 2 * 128 * 64, 2);
  const auto right = model.MoveCycles(MemorySpace::Right, 2 * 64 * 128, 2);
  const auto grid_load = left + 2 * right;
  const auto grid_compute = std::max(grid_load, 4 * static_cast<double>(model.MadCycles(64, 64, 64, 16)));
  const auto uniform = 4 * drain(64, 64);
  const auto buffered = model.EstimateMatmul(grid);
  assert(buffered.load_cycles == grid_load);
  assert(buffered.cycles ==
         std::llround(std::max(grid_compute, uniform) + std::min(grid_compute, uniform) / 4));
  grid.reuse = Model::PanelReuse::ChooseCheaper;
  assert(model.PreferRowsOuter(grid) == (grid_load <= 2 * left + right));
  assert(model.EstimateMatmul(grid).load_cycles == std::min(grid_load, 2 * left + right));

  // A fresh reduction initializes just once per output, even with a K peel.
  auto split = model;
  split.mad_init_head_cycles = split.mad_head_cycles + 17;
  assert(split.MadCycles(64, 32, 64, 16, true) - split.MadCycles(64, 32, 64, 16, false) == 17);
  split.bw_l0a = split.bw_l0b = 4096;
  split.move_head_cycles = 0;
  const auto fresh = split.EstimateMatmul(plan);
  plan.read_c = true;
  const auto accum = split.EstimateMatmul(plan);
  assert(fresh.cycles == accum.cycles + 4LL * 17);
  assert(accum.traffic_bytes == fresh.traffic_bytes + 4LL * 80 * 96);
}

void TestTarget(const backend::Backend& bk, bool a5) {
  const auto& model = bk.RequireExtension<backend::AscendL0Spec>().cost_model;
  TestTransfers(bk, model, a5);
  TestMatrix(bk, model);
  TestMxCost(bk, model, a5);
  TestVector(bk, model);
  TestControlAndPeers(bk, model, a5);
  if (a5) TestDirectPeerWindows(bk, model);
  TestTiledCost(model);
}

}  // namespace

int main() {
  try {
    TestTarget(backend::Backend910::Instance(), false);
    TestTarget(backend::Backend950::Instance(), true);
  } catch (const std::exception& error) {
    std::cerr << "Operation cost test failed: " << error.what() << '\n';
    return 1;
  }
}
