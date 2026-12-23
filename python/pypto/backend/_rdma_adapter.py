# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""A3 native RDMA session/event adapter emitted into the business AIV kernel."""

from pypto import pypto_core as core
from pypto.pypto_core import ir


def uses_rdma(func: ir.Function) -> bool:
    """Recognize the engine constructor, including kernels without submissions."""

    class Finder(ir.IRVisitor):
        found = False

        def visit_call(self, op: ir.Call) -> None:
            if op.op.name == ir.get_op("pld.system.make_session").name:
                self.found |= op.kwargs.get("engine", 0) == int(ir.CommEngine.RDMA)
            super().visit_call(op)

    finder = Finder()
    finder.visit_stmt(func.body)
    return finder.found


_COMMON = r"""
using PyptoRdmaScratch = pto::Tile<pto::TileType::Vec, uint8_t, 1, 512, pto::BLayout::RowMajor, -1, -1>;
static __aicore__ auto pypto_rdma_native_scratch(PyptoRdmaScratch storage) {
  constexpr uint32_t bytes = pto::comm::rdma::kRdmaScratchBytes;
  pto::Tile<pto::TileType::Vec, uint8_t, 1, bytes> scratch;
  // The planner owns the full 512-byte allocation; its upper half avoids UB0.
  pto::TASSIGN(scratch, reinterpret_cast<uint64_t>(storage.data()) + bytes);
  return scratch;
}
extern "C" {
static __aicore__ pto::comm::AsyncSession pypto_rdma_make_session(
    __gm__ int64_t* args, __gm__ int64_t* context, PyptoRdmaScratch storage) {
  auto ctx = get_async_ctx(args);
  auto* comm = reinterpret_cast<__gm__ CommContext*>(context);
  pto::comm::AsyncSession session{};
  if (comm == nullptr || !async_ctx_is_deferred(ctx) || comm->rankNum == 0 ||
      comm->rankNum > COMM_MAX_RANK_NUM || comm->rankId >= comm->rankNum) {
    simpler::rdma::fail_request(ctx);
    return session;
  }
  const auto& workspace = comm_workspace<CommWorkspaceKind::RDMA>(*comm);
  if (workspace.addr == 0 || workspace.addr % alignof(pto::comm::rdma::RdmaInfo) != 0 ||
      workspace.size < sizeof(pto::comm::rdma::RdmaInfo)) {
    simpler::rdma::fail_request(ctx);
    return session;
  }
  auto scratch = pypto_rdma_native_scratch(storage);
  // Use the peer-independent builder. Each request selects its own remote rank on QP 0.
  if (!pto::comm::BuildAsyncSession<pto::comm::DmaEngine::RDMA>(
          scratch, reinterpret_cast<__gm__ uint8_t*>(workspace.addr), comm->rankId, session, 0)) {
    simpler::rdma::fail_request(ctx);
  }
  return session;
}
}
template <bool Put, typename T>
static __aicore__ void pypto_rdma_submit(
    __gm__ int64_t* args, const pto::comm::AsyncSession& session,
    __gm__ int64_t* local_context, __gm__ int64_t* remote_context,
    __gm__ T* dst, __gm__ T* src, int64_t bytes, int64_t peer) {
  auto ctx = get_async_ctx(args);
  auto* comm = reinterpret_cast<__gm__ CommContext*>(local_context);
  if (!session.valid || session.engine != pto::comm::DmaEngine::RDMA ||
      comm == nullptr || local_context != remote_context || session.cfg.rdma.myPe != comm->rankId ||
      comm->rankNum == 0 || comm->rankNum > COMM_MAX_RANK_NUM ||
      comm->rankId >= comm->rankNum || peer < 0 || static_cast<uint64_t>(peer) >= comm->rankNum ||
      bytes <= 0 || bytes > INT32_MAX || bytes % sizeof(T) != 0) {
    simpler::rdma::fail_request(ctx);
    return;
  }
  const uint64_t base = comm->windowsIn[comm->rankId];
  const uint64_t dst_addr = reinterpret_cast<uint64_t>(dst);
  const uint64_t src_addr = reinterpret_cast<uint64_t>(src);
  if (base == 0 || dst_addr < base || src_addr < base ||
      static_cast<uint64_t>(bytes) > comm->winSize ||
      dst_addr - base > comm->winSize - bytes || src_addr - base > comm->winSize - bytes) {
    simpler::rdma::fail_request(ctx);
    return;
  }
  const auto& domain_workspace = comm_workspace<CommWorkspaceKind::RDMA>(*comm);
  auto* workspace = reinterpret_cast<__gm__ uint8_t*>(domain_workspace.addr);
  if (domain_workspace.size < sizeof(pto::comm::rdma::RdmaInfo) ||
      session.contextGm != workspace) {
    simpler::rdma::fail_request(ctx);
    return;
  }
  auto* info = simpler::comm::async::rdma::in_die_workspace(
      workspace, static_cast<uint32_t>(peer), comm->rankId);
  if (info == nullptr || info->rankCount != comm->rankNum ||
      reinterpret_cast<__gm__ pto::comm::rdma::RdmaMemInfo*>(info->memPtr)[comm->rankId].addr != base) {
    simpler::rdma::fail_request(ctx);
    return;
  }
  const int64_t elems = bytes / sizeof(T);
  using Shape = pto::Shape<1, 1, 1, 1, pto::DYNAMIC>;
  using Stride = pto::Stride<pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, pto::DYNAMIC, 1>;
  using Flat = pto::GlobalTensor<T, Shape, Stride>;
  const auto shape = Shape(1, 1, 1, 1, elems);
  const auto stride = Stride(elems, elems, elems, elems, 1);
  Flat destination(dst, shape, stride);
  Flat source(src, shape, stride);
  const auto rank = static_cast<uint32_t>(peer);
  const auto local_rank = session.cfg.rdma.myPe;
  const auto request = Put ?
      RdmaTput(RdmaPeerTensor(destination, workspace, rank, local_rank), source, workspace, rank) :
      RdmaTget(destination, RdmaPeerTensor(source, workspace, rank, local_rank), workspace, rank);
  // Simpler registers one completion per post. Without a retry continuation, BUSY must fail the task.
  if (!send_request_entry(ctx, request, session)) simpler::rdma::fail_request(ctx);
}
"""


class _SessionDefinitions(ir.IRVisitor):
    """Resolve unique session definitions once per function, including aliases."""

    def __init__(self, func: ir.Function) -> None:
        super().__init__()
        self.values: dict[int, list[ir.Expr]] = {}
        self.resolved: dict[int, ir.Call | None] = {}
        self.visit_stmt(func.body)

    def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
        self.values.setdefault(op.var.unique_id, []).append(op.value)
        super().visit_assign_stmt(op)

    def resolve(self, expr: ir.Expr) -> ir.Call | None:
        if isinstance(expr, ir.Var):
            key = expr.unique_id
            if key not in self.resolved:
                self.resolved[key] = None  # Break loop-carried cycles.
                values = self.values.get(key, [])
                if len(values) == 1:
                    self.resolved[key] = self.resolve(values[0])
            return self.resolved[key]
        return expr if isinstance(expr, ir.Call) else None


def generate_rdma_adapter(*functions: ir.Function) -> str:
    """Render only dtype/direction adapters present in materialized RDMA kernels."""
    pairs: set[tuple[bool, core.DataType]] = set()

    class Finder(ir.IRVisitor):
        def __init__(self, func: ir.Function) -> None:
            super().__init__()
            self.definitions = _SessionDefinitions(func)

        def visit_call(self, op: ir.Call) -> None:
            for name, put in (("pld.tensor.put_async_event", True), ("pld.tensor.get_async_event", False)):
                if op.op.name == ir.get_op(name).name:
                    builder = self.definitions.resolve(op.args[3])
                    if (
                        builder is None
                        or builder.op.name != ir.get_op("pld.system.make_session").name
                        or builder.kwargs.get("engine", 0) != int(ir.CommEngine.RDMA)
                    ):
                        continue
                    tensor_type = op.args[0].type
                    assert isinstance(tensor_type, (ir.TensorType, ir.DistributedTensorType))
                    pairs.add((put, tensor_type.dtype))
            super().visit_call(op)

    for func in functions:
        Finder(func).visit_stmt(func.body)
    parts = [_COMMON]
    for put, dtype in sorted(pairs, key=lambda pair: (pair[0], str(pair[1]))):
        suffix = core.codegen.data_type_to_mlir(dtype)
        cpp = dtype.to_c_type_string()
        direction = "put" if put else "get"
        parts.append(f"""extern "C" {{
static __aicore__ void pypto_rdma_{direction}_{suffix}(
    __gm__ int64_t* args, const pto::comm::AsyncSession& session, PyptoRdmaScratch /* keep UB live */,
    __gm__ int64_t* local_context, __gm__ int64_t* remote_context,
    __gm__ {cpp}* dst, __gm__ {cpp}* src, int64_t bytes, int64_t peer) {{
  pypto_rdma_submit<{str(put).lower()}>(
      args, session, local_context, remote_context, dst, src, bytes, peer);
}}
}}""")
    return "\n".join(parts)
