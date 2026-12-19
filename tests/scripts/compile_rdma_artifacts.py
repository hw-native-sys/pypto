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
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--artifacts", type=Path, help="Compile prepared distributed kernel configurations")
    group.add_argument("--wrappers", type=Path, help="Link only the wrappers emitted by the PTOAS suite")
    options = parser.parse_args()
    output = Path("build/rdma-native")
    output.mkdir(parents=True, exist_ok=True)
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
                if not binary.startswith(b"\x7fELF"):
                    raise RuntimeError(f"Invalid device ELF for {kernel['source']}")
                (output / f"artifact-{count}.elf").write_bytes(binary)
                count += 1
                print(f"Compiled {path.parent.name}/{kernel['name']}: {len(binary)} bytes", flush=True)
        if rdma_count == 0:
            raise RuntimeError("Distributed artifacts contain no RDMA session constructor")
        print(f"Compiled {count} distributed kernels, including {rdma_count} RDMA kernels")
        return
    # The host PTOAS suite emits the wrappers. A3 integration links exactly
    # those sources with PyPTO's compiler and the runtime-selected SDK flags.
    for name, core, expected in (
        ("constructor_kernel", "aiv", 4),
        ("rdma_kernel", "aiv", 6),
        ("kernel_aic", "aic", 1),
        ("kernel_aiv", "aiv", 1),
    ):
        sources = sorted(options.wrappers.rglob(f"{name}.cpp"))
        if len(sources) != expected:
            raise RuntimeError(f"Expected {expected} {name} wrappers, found {len(sources)}")
        for index, source in enumerate(sources):
            binary = compiler.compile_incore(
                str(source),
                core_type=core,
                pto_isa_root=str(options.pto_isa_root.resolve()),
                runtime_name="tensormap_and_ringbuffer",
            )
            if not binary.startswith(b"\x7fELF"):
                raise RuntimeError(f"Invalid device ELF for {source}")
            (output / f"{name}-{index}.elf").write_bytes(binary)
            print(f"Compiled {source}: {len(binary)} bytes", flush=True)


if __name__ == "__main__":
    main()
