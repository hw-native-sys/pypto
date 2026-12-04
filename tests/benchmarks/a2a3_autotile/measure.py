# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Measure one matched shard. Each TSV row contains a label and an artifact directory."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from pypto import ir
from pypto.runtime import benchmark


def offsets(rows, cols, layout, itemsize):
    r = torch.arange(rows, dtype=torch.int64)[:, None]
    c = torch.arange(cols, dtype=torch.int64)[None, :]
    if layout == "ND":
        return r * cols + c
    if layout == "DN":
        return c * rows + r
    c0 = 32 // itemsize
    if rows % 16 or cols % c0:
        raise ValueError("NZ extent requires padding; verify the published runtime ABI before timing")
    return ((c // c0 * (rows // 16) + r // 16) * 16 + r % 16) * c0 + c % c0


def encode(tensor, layout):
    ix = offsets(*tensor.shape, layout, tensor.element_size()).reshape(-1)
    flat = torch.empty_like(tensor).reshape(-1)
    flat[ix] = tensor.reshape(-1)
    return flat.reshape(tensor.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("arms", type=Path, help="TSV with label and artifact directory, including auto and repeat")
    p.add_argument("log", type=Path)
    for key, default in (("seed", 101), ("blocks", 4), ("warmup", 10), ("rounds", 10), ("device", 0)):
        p.add_argument("--" + key, type=int, default=default)
    a = p.parse_args()
    assert a.blocks >= 2 and a.blocks % 2 == 0 and a.rounds >= 1 and a.warmup >= 1
    arms = {}
    for line in a.arms.read_text().splitlines():
        label, path = line.split("\t")
        assert label not in arms
        arms[label] = Path(path).resolve()
    assert arms["auto"] == arms["repeat"], "use the same loaded artifact for both control labels"
    metadata = json.loads((arms["auto"] / "compiled_meta.json").read_text())["params"]
    assert len(metadata) == 3 and [x["name"] for x in metadata] == ["a", "b", "c"]
    logical = [tuple(x["shape"]) for x in metadata]
    m, k = logical[0]
    kb, n = logical[1]
    assert kb == k and logical[2] == (m, n)
    layouts = [x.get("layout", "ND") for x in metadata]
    gen = torch.Generator().manual_seed(a.seed)
    logical_a, logical_b = [
        torch.randint(-3, 4, dims, generator=gen, dtype=torch.int64) for dims in logical[:2]
    ]
    expected = logical_a @ logical_b
    dtype = {
        "bfloat16": torch.bfloat16,
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
        "int8": torch.int8,
    }
    acc = torch.int32 if dtype[metadata[0]["dtype"]] == torch.int8 else torch.float32
    inp = [
        encode(t.to(dtype[s["dtype"]]), layout)
        for t, s, layout in zip((logical_a, logical_b), metadata, layouts)
    ]
    ix = offsets(m, n, layouts[2], torch.empty((), dtype=acc).element_size())
    digests = {}
    for label, path in arms.items():
        params = json.loads((path / "compiled_meta.json").read_text())["params"]
        assert params == metadata, "a matched shard requires one external ABI"
        digests[label] = hashlib.sha256((path / "ptoas/mm.pto").read_bytes()).hexdigest()
    with a.log.open("x") as out:
        for block in range(a.blocks):
            order = list(arms)
            random.Random(a.seed + block // 2).shuffle(order)
            if block % 2:
                order.reverse()
            for pos, label in enumerate(order):
                compiled = ir.CompiledProgram.from_dir(arms[label], platform="a2a3")
                result = torch.full((m, n), -2147483648 if acc == torch.int32 else math.nan, dtype=acc)
                stats = benchmark(
                    compiled,
                    [*inp, result],
                    platform="a2a3",
                    device_id=a.device,
                    rounds=a.rounds,
                    warmup=a.warmup,
                )
                torch.testing.assert_close(result.reshape(-1)[ix], expected.to(acc), rtol=0, atol=0)
                times = list(stats.device_wall_us)
                assert len(times) == a.rounds and all(math.isfinite(t) and t > 0 for t in times)
                print(
                    json.dumps(
                        dict(
                            label=label,
                            artifact=str(arms[label]),
                            pto=digests[label],
                            seed=a.seed,
                            block=block,
                            position=pos,
                            device=a.device,
                            exact=True,
                            device_wall_us=times,
                        )
                    ),
                    file=out,
                    flush=True,
                )


if __name__ == "__main__":
    main()
