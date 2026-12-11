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
#include "backend/rdma/rdma_event_kernel.h"
using PyptoRdmaScratch = pto::Tile<pto::TileType::Vec, uint8_t, 1, 512, pto::BLayout::RowMajor, -1, -1>;
extern "C" {
static __aicore__ simpler::rdma::Session pypto_rdma_make_session(
    __gm__ int64_t* args, __gm__ int64_t* context, PyptoRdmaScratch scratch) {
  return simpler::rdma::make_session(args, context, scratch);
}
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
            for name, put in (("pld.tile.put_async", True), ("pld.tile.get_async", False)):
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
    simpler::rdma::Session& session, PyptoRdmaScratch scratch,
    __gm__ int64_t* local_context, __gm__ int64_t* remote_context,
    __gm__ {cpp}* dst, __gm__ {cpp}* src, int64_t bytes, int64_t peer) {{
  simpler::rdma::submit<{str(put).lower()}>(
      session, scratch, local_context, remote_context, dst, src, bytes, peer);
}}
}}""")
    return "\n".join(parts)
