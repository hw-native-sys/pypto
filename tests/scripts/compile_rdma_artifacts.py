# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Compile the generated RDMA matrix through the production PyPTO compiler."""

import argparse
import runpy
from pathlib import Path

from pypto.runtime.kernel_compiler import KernelCompiler


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pto_isa_root", type=Path)
    parser.add_argument("--artifacts", type=Path, help="Compile prepared distributed kernel configurations")
    options = parser.parse_args()
    output = Path("build/rdma-native")
    compiler = KernelCompiler("a2a3")
    if options.artifacts is not None:
        configurations = sorted(options.artifacts.rglob("kernel_config.py"))
        if not configurations:
            raise RuntimeError("No distributed kernel configurations were generated")
        count, rdma_count = 0, 0
        for path in configurations:
            config = runpy.run_path(str(path))
            for kernel in config["KERNELS"]:
                rdma_count += "pypto_rdma_make_session" in Path(kernel["source"]).read_text()
                binary = compiler.compile_incore(
                    kernel["source"],
                    core_type=kernel["core_type"],
                    pto_isa_root=str(options.pto_isa_root.resolve()),
                    runtime_name="tensormap_and_ringbuffer",
                    extra_include_dirs=kernel.get("extra_include_dirs"),
                )
                (output / f"artifact-{count}.elf").write_bytes(binary)
                count += 1
                print(f"Compiled {path.parent.name}/{kernel['name']}: {len(binary)} bytes", flush=True)
        if rdma_count == 0:
            raise RuntimeError("Distributed artifacts contain no RDMA session constructor")
        print(f"Compiled {count} distributed kernels, including {rdma_count} RDMA kernels")
        return
    sources = sorted((output / "pytest").rglob("rdma_kernel.cpp"))
    # Both planners generate GET, PUT and a GET/PUT pair sharing one native session.
    if len(sources) != 6:
        raise RuntimeError(f"Expected six generated RDMA kernels, found {len(sources)}")
    for index, source in enumerate(sources):
        binary = compiler.compile_incore(
            str(source),
            pto_isa_root=str(options.pto_isa_root.resolve()),
            runtime_name="tensormap_and_ringbuffer",
        )
        (output / f"generated-{index}.elf").write_bytes(binary)
        print(f"Compiled {source.parent.name}: {len(binary)} bytes", flush=True)


if __name__ == "__main__":
    main()
