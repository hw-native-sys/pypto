# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import argparse
import hashlib
import importlib
import itertools
import json
import os
from pathlib import Path


def tensor(rows, cols, dtype, layout):
    view = (
        f"pl.{layout}" if layout != "DN" else f"pl.TensorView(stride=[1,{rows}], layout=pl.TensorLayout.DN)"
    )
    return f"pl.Tensor[[{rows},{cols}], pl.{dtype}, {view}]"


def compile_one(m, n, k, dtype, layouts, planner, out):
    pl = importlib.import_module("pypto.language")
    backend = importlib.import_module("pypto.backend")
    ir = importlib.import_module("pypto.ir")
    passes = importlib.import_module("pypto.pypto_core").passes
    if planner != "PYPTO":
        raise ValueError("This sweep requires the PYPTO memory planner")
    acc = "INT32" if dtype == "INT8" else "FP32"
    a, b, c = tensor(m, k, dtype, layouts[0]), tensor(k, n, dtype, layouts[1]), tensor(m, n, acc, layouts[2])
    signature = f"self, a:{a}, b:{b}, c:pl.Out[{c}]"
    src = f"""
@pl.program
class Probe:
    @pl.function(type=pl.FunctionType.InCore)
    def mm({signature}) -> {c}:
        lhs = pl.load(a,[0,0],[{m},{k}],target_memory=pl.Mem.Mat)
        rhs = pl.load(b,[0,0],[{k},{n}],target_memory=pl.Mem.Mat)
        return pl.store(pl.matmul(lhs,rhs,out_dtype=pl.{acc}),[0,0],c)
    @pl.function(type=pl.FunctionType.Orchestration)
    def main({signature}) -> {c}:
        return self.mm(a,b,c)
"""
    ir.compile(
        pl.parse(src, filename="<a2a3-autotile-sweep>"),
        strategy=ir.OptimizationStrategy.Default,
        backend_type=backend.BackendType.Ascend910,
        memory_planner=passes.MemoryPlanner.PYPTO,
        skip_ptoas=False,
        dump_passes=ir.PassDumpLevel.EXPLICIT,
        output_dir=str(out),
    )
    assert (out / "kernels/aic/mm.cpp").is_file()


# Tuple order is M, N, K. Preserve the original held-out shape assignments.
TRAIN = [(32, 32, 32), (16, 64, 512), (256, 128, 256), (96, 512, 16), (192, 400, 16), (128, 128, 128)]
HOLDOUT = [(16, 128, 256), (64, 512, 64), (96, 528, 16)]
LAYOUT_CONTROLS = {(32, 32, 32), (16, 64, 512)}
BOUNDARY = [(96, 496, 16), (96, 544, 16)]


def manifest():
    for shape in TRAIN + HOLDOUT:
        for dtype in ("BF16", "FP16", "FP32", "INT8"):
            sources = (
                itertools.product(("ND", "DN", "NZ"), repeat=2)
                if (dtype == "BF16" and shape in LAYOUT_CONTROLS)
                else [("ND", "ND")]
            )
            for a, b in sources:
                for c in ("ND",) if dtype == "INT8" else ("ND", "NZ"):
                    yield (*shape, dtype, a, b, c, "PYPTO")
    for shape in BOUNDARY:
        for c in ("ND", "NZ"):
            yield (*shape, "BF16", "ND", "ND", c, "PYPTO")


def record_selection(trace, args, receipt):
    lines = trace.read_text().splitlines() if trace.exists() else []
    groups = []
    for line in lines:
        if line.startswith("begin "):
            groups.append({"rows": []})
        elif line.startswith("end "):
            groups[-1]["winner"], groups[-1]["selected"] = map(int, line.split()[1:])
        elif line.startswith("refused "):
            groups[-1]["refused"] = line
        else:
            groups[-1]["rows"].append(line)
    if not groups:
        raise ValueError("pass bypassed the chooser; inspect pass dump and preserve stock artifact")
    for group in groups:
        rows = group["rows"]
        assert rows and "selected" in group and all(int(r.split()[0]) == i for i, r in enumerate(rows)), (
            "incomplete trace"
        )
    rows = groups[0]["rows"]
    automatic, selected = groups[0]["winner"], groups[0]["selected"]
    assert selected == (args.index if args.action == "force" else automatic)
    receipt.update(
        candidates=len(rows),
        automatic=automatic,
        selected=selected,
        invocations=len(groups),
        catalogue_sha256=hashlib.sha256(("\n".join(rows) + "\n").encode()).hexdigest(),
        selected_row=rows[selected],
        final_row=groups[-1]["rows"][groups[-1]["selected"]],
    )
    if args.action == "force" and any("refused" in g for g in groups):
        raise ValueError(
            "emitter replan excludes forced tuple; fallback artifact must not be timed as requested"
        )
    if args.action == "force":
        assert all(g["rows"][g["selected"]].split()[1:7] == rows[selected].split()[1:7] for g in groups)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("manifest", "stock", "plan", "force"))
    parser.add_argument("--contract", type=int)
    parser.add_argument("--index", type=int)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    contracts = list(manifest())
    if args.action == "manifest":
        print("id\tM\tN\tK\tdtype\tA\tB\tC\tplanner")
        for idx, row in enumerate(contracts):
            print(idx, *row, sep="\t")
        return
    if args.contract not in range(len(contracts)) or args.out is None:
        parser.error("provide a valid --contract and a fresh --out directory")
    if (args.action == "force") != (args.index is not None) or (args.index is not None and args.index < 0):
        parser.error("force requires a nonnegative --index")
    dst = args.out.resolve()
    dst.mkdir(parents=True, exist_ok=False)
    m, n, k, dtype, a, b, c, planner = contracts[args.contract]
    trace = dst / "chooser.txt"
    os.environ.pop("SWEEP_L0_FORCE", None)
    os.environ.pop("SWEEP_L0_TRACE", None)
    os.environ["PYPTO_CACHE"] = "0"
    if args.action != "stock":
        os.environ["SWEEP_L0_TRACE"] = str(trace)
    if args.action == "force":
        os.environ["SWEEP_L0_FORCE"] = str(args.index)
    receipt = dict(
        contract=args.contract,
        dimensions=[m, n, k],
        dtype=dtype,
        layouts=[a, b, c],
        planner=planner,
        requested_index=args.index,
    )
    try:
        compile_one(m, n, k, dtype, (a, b, c), planner, dst / "artifact")
        if args.action != "stock":
            record_selection(trace, args, receipt)
        receipt["state"] = "ptoas_codegen"
    except Exception as failure:
        receipt.update(state="needs_classification", diagnostic=str(failure))
        raise
    finally:
        (dst / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
