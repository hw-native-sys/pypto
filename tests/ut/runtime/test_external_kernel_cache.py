# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Regression tests for compiled kernel binary cache identity."""

import hashlib
from types import SimpleNamespace
from typing import Any

import pytest
from pypto._external_source import external_source_digest, kernel_binary_cache_path


class _Compiler:
    def __init__(self, *, runtime_include_dirs=()):
        self.calls = []
        self.sdk: Any = SimpleNamespace(incore_compile_cache_token=lambda core_type: {"flags": []})
        self.runtime_include_dirs = list(runtime_include_dirs)

    def get_incore_include_dirs(self):
        return []

    def get_kernel_include_dirs(self, runtime_name):
        del runtime_name
        return self.runtime_include_dirs

    def vpto_cache_identity(self, sources, core_type, *, snapshot=None):
        return external_source_digest(sources, metadata=(core_type,))

    def compile_incore(self, source, **kwargs):
        self.calls.append((source, kwargs))
        return f"{kwargs['core_type']} binary".encode()


def _kernel(source, core_type, func_id) -> dict[str, Any]:
    return {
        "source": str(source),
        "core_type": core_type,
        "func_id": func_id,
        "external": True,
    }


def _cache_path(
    cache_dir,
    kernel,
    platform,
    *,
    pto_isa_root="/pto-isa",
    runtime_name="runtime",
    include_dirs=(),
):
    path = kernel_binary_cache_path(
        cache_dir,
        source=kernel["source"],
        core_type=kernel["core_type"],
        func_id=kernel["func_id"],
        platform=platform,
        external=kernel["external"],
        pto_isa_root=pto_isa_root,
        runtime_name=runtime_name,
        include_dirs=include_dirs,
    )
    options = hashlib.sha256(b"[]").hexdigest()[:24]
    return path.with_name(f"{path.stem}_options_{options}{path.suffix}")


def test_external_cache_separates_core_types_and_tracks_includes(tmp_path):
    include = tmp_path / "impl.cce"
    include.write_text("constexpr int VALUE = 1;\n")
    source = tmp_path / "entry.cpp"
    source.write_text('#include "impl.cce"\n')
    cache = tmp_path / "cache"
    aic = _kernel(source, "aic", 0)
    aiv = _kernel(source, "aiv", 1)

    aic_path = _cache_path(cache, aic, "a2a3")
    aiv_path = _cache_path(cache, aiv, "a2a3")
    assert aic_path != aiv_path

    include.write_text("constexpr int VALUE = 2;\n")
    changed_path = _cache_path(cache, aic, "a2a3")
    assert changed_path != aic_path


def test_external_cache_tracks_compiler_include_headers_at_same_root(tmp_path):
    pto_isa_root = tmp_path / "pto-isa"
    pto_include = pto_isa_root / "include"
    runtime_include = tmp_path / "runtime"
    pto_include.mkdir(parents=True)
    runtime_include.mkdir()
    intrinsic = pto_include / "intrinsic.h"
    runtime_header = runtime_include / "runtime_header.h"
    intrinsic.write_text("constexpr int PTO_VALUE = 1;\n")
    runtime_header.write_text("constexpr int RUNTIME_VALUE = 1;\n")
    source = tmp_path / "entry.cpp"
    source.write_text("#include <intrinsic.h>\n#include <runtime_header.h>\n")
    kernel = _kernel(source, "aiv", 0)
    include_dirs = [runtime_include]

    initial_path = _cache_path(
        tmp_path / "cache",
        kernel,
        "a2a3",
        pto_isa_root=str(pto_isa_root),
        include_dirs=include_dirs,
    )
    intrinsic.write_text("constexpr int PTO_VALUE = 2;\n")
    pto_changed_path = _cache_path(
        tmp_path / "cache",
        kernel,
        "a2a3",
        pto_isa_root=str(pto_isa_root),
        include_dirs=include_dirs,
    )
    runtime_header.write_text("constexpr int RUNTIME_VALUE = 2;\n")
    runtime_changed_path = _cache_path(
        tmp_path / "cache",
        kernel,
        "a2a3",
        pto_isa_root=str(pto_isa_root),
        include_dirs=include_dirs,
    )

    assert pto_changed_path != initial_path
    assert runtime_changed_path != pto_changed_path


def test_package_headers_only_invalidate_hardware_cache(tmp_path):
    source = tmp_path / "entry.cpp"
    source.write_text("#include <pto/rdma.h>\n")
    header = tmp_path / "isa/pkg_inc/pto/rdma.h"
    header.parent.mkdir(parents=True)
    header.touch()
    kernel = _kernel(source, "aiv", 0)

    def key(platform):
        return _cache_path(tmp_path, kernel, platform, pto_isa_root=tmp_path / "isa")

    hardware, simulator = key("a5"), key("a5sim")
    header.write_text("// changed\n")
    assert key("a5") != hardware
    assert key("a5sim") == simulator


def test_external_compile_ignores_source_sidecar(tmp_path, device_runner):
    source = tmp_path / "entry.cpp"
    source.write_text("// external\n")
    sidecar = source.with_suffix(".so")
    sidecar.write_bytes(b"stale wrong-core binary")
    compiler_stub = _Compiler()

    raw, kernel_binary = device_runner._compile_single_kernel(
        _kernel(source, "aiv", 7),
        compiler_stub,
        "a2a3sim",
        "/pto-isa",
        "runtime",
        cache_dir=tmp_path / "cache",
    )

    assert raw == b"aiv binary"
    assert kernel_binary == raw
    assert [call[1]["core_type"] for call in compiler_stub.calls] == ["aiv"]
    assert sidecar.read_bytes() == b"stale wrong-core binary"


def test_external_compile_forwards_descriptor_include_dirs(tmp_path, device_runner):
    source = tmp_path / "entry.cpp"
    source.write_text("// external\n")
    include_dir = tmp_path / "include"
    include_dir.mkdir()
    kernel = _kernel(source, "aiv", 8)
    kernel["extra_include_dirs"] = [str(include_dir)]
    compiler_stub = _Compiler()

    device_runner._compile_single_kernel(
        kernel,
        compiler_stub,
        "a2a3sim",
        "/pto-isa",
        "runtime",
    )

    assert compiler_stub.calls[0][1]["extra_include_dirs"] == [str(include_dir)]


def test_generated_cache_separates_simulator_and_device_platforms(tmp_path):
    source = tmp_path / "entry.cpp"
    source.write_text("// generated\n")
    kernel = _kernel(source, "aiv", 0)
    kernel["external"] = False

    sim_path = _cache_path(tmp_path, kernel, "a2a3sim")
    device_path = _cache_path(tmp_path, kernel, "a2a3")

    assert sim_path != device_path


def test_external_cache_is_relocatable(tmp_path):
    cache = tmp_path / "cache"

    def build_tree(root):
        pto_include = root / "pto-isa" / "include"
        runtime_include = root / "runtime"
        source_dir = root / "kernel"
        pto_include.mkdir(parents=True)
        runtime_include.mkdir()
        source_dir.mkdir()
        (pto_include / "intrinsic.h").write_text("constexpr int PTO_VALUE = 1;\n")
        (runtime_include / "runtime_header.h").write_text("constexpr int RUNTIME_VALUE = 1;\n")
        source = source_dir / "entry.cpp"
        source.write_text("#include <intrinsic.h>\n#include <runtime_header.h>\n")
        return source, root / "pto-isa", runtime_include

    source_a, pto_root_a, runtime_a = build_tree(tmp_path / "host-a")
    source_b, pto_root_b, runtime_b = build_tree(tmp_path / "host-b")

    path_a = _cache_path(
        cache,
        _kernel(source_a, "aiv", 0),
        "a2a3",
        pto_isa_root=pto_root_a,
        include_dirs=[runtime_a],
    )
    path_b = _cache_path(
        cache,
        _kernel(source_b, "aiv", 0),
        "a2a3",
        pto_isa_root=pto_root_b,
        include_dirs=[runtime_b],
    )

    assert path_a == path_b


def test_vpto_build_ignores_sidecars_and_separates_cache(
    tmp_path, monkeypatch, device_elf, device_runner, simpler_elf
):
    runner = device_runner
    source = tmp_path / "entry.cpp"
    source.write_text("// generated")
    helper = tmp_path / "helper.pto"
    helper.write_text("module {}")
    kernel = dict(
        source=str(source), core_type="aiv", func_id=0, code_name="entry", vpto_sources=[str(helper)]
    )
    compiler = _Compiler()
    original_compile = compiler.compile_incore

    def compile_image(*args, **kwargs):
        original_compile(*args, **kwargs)
        return device_elf()

    monkeypatch.setattr(compiler, "compile_incore", compile_image)
    source.with_suffix(".o").write_bytes(b"stale")
    source.with_name(f"entry_{runner._generated_cache_identity(kernel)}.o").write_bytes(b"stale")
    raw, _ = runner._compile_single_kernel(kernel, compiler, "a5", "isa", "runtime")
    assert raw != b"stale"
    assert compiler.calls[0][1]["vpto_sources"] == (str(helper),)

    def key():
        return runner._kernel_cache_file(tmp_path, kernel, "a5", "isa", "runtime", compiler)

    first = key()
    sharing_key = runner._generated_code_key(kernel)
    helper.write_text("module { /* changed */ }")
    assert key() != first
    # Sharing within one compiler context must observe content changes too.
    assert runner._generated_code_key(kernel) != sharing_key
    plain = dict(kernel, vpto_sources=[])
    assert runner._generated_code_key(plain) != runner._generated_code_key(kernel)
    with pytest.raises(ValueError, match="VPTO helpers require"):
        runner._kernel_cache_file(tmp_path, kernel, "a5sim", "isa", "runtime", compiler)


def test_vpto_publication_uses_precompile_identity(
    tmp_path, monkeypatch, device_runner, device_elf, simpler_elf
):
    runner = device_runner
    source = tmp_path / "kernel.cpp"
    source.write_text("void kernel() {}")
    helper = tmp_path / "helper.pto"
    helper.write_text("// pypto.reg_auto_sync: false\nmodule {}")
    kernel = _kernel(source, "aiv", 0)
    kernel["vpto_sources"] = [str(helper)]
    compiler = _Compiler()
    cache = tmp_path / "cache"
    before = runner._kernel_cache_file(cache, kernel, "a5", "isa", "runtime", compiler)

    def compile_with_edit(source, **kwargs):
        # Model an edit while compiling the already-selected source snapshot.
        helper.write_text("// pypto.reg_auto_sync: true\nmodule {}")
        return device_elf(text=b"snapshot binary")

    monkeypatch.setattr(compiler, "compile_incore", compile_with_edit)
    runner._compile_single_kernel(kernel, compiler, "a5", "isa", "runtime", cache_dir=cache)
    after = runner._kernel_cache_file(cache, kernel, "a5", "isa", "runtime", compiler)
    assert before != after
    assert before.read_bytes() == device_elf(text=b"snapshot binary")
    assert not after.exists()


@pytest.mark.parametrize("core", ["aic", "aiv"])
def test_strict_external_compilation_never_uses_stripped_cache(tmp_path, device_runner, monkeypatch, core):
    from types import SimpleNamespace  # noqa: PLC0415

    source = tmp_path / "entry.cpp"
    source.write_text("// native callback\n")
    source.with_suffix(".o").write_bytes(b"stale object")
    header = tmp_path / "asc/include/c_api/asc_simd.h"
    header.parent.mkdir(parents=True)
    header.touch()
    compiler = _Compiler()
    compiler.sdk = SimpleNamespace(ccec=SimpleNamespace(ascend_home_path=str(tmp_path)))
    kernel = {**_kernel(source, core, 0), "binary_policy": "a5-text-only"}
    monkeypatch.setattr(device_runner._device_image, "validate_device_entry", lambda raw: None)
    monkeypatch.setattr(device_runner._device_image, "extract_device_text", lambda raw: raw)
    for _ in range(2):
        device_runner._compile_single_kernel(
            kernel, compiler, "a5", "isa", "tensormap_and_ringbuffer", cache_dir=tmp_path / "cache"
        )
    assert len(compiler.calls) == 2
    assert all(options["text_only"] for _, options in compiler.calls)
    assert not (tmp_path / "cache").exists()
    assert source.with_suffix(".o").read_bytes() == b"stale object"
    assert str(header.parents[1]) in compiler.calls[0][1]["extra_include_dirs"]


def test_unknown_binary_policy_fails_before_compilation(tmp_path, device_runner):
    compiler = _Compiler()
    kernel = {**_kernel(tmp_path / "entry.cpp", "aiv", 0), "binary_policy": "future-policy"}
    with pytest.raises(ValueError, match="Unsupported external binary policy"):
        device_runner._compile_single_kernel(kernel, compiler, "a5", "isa", "runtime")
    assert not compiler.calls


def test_generated_cache_tracks_sdk_flags_without_duplicate_helper_hash(tmp_path, device_runner):
    include = tmp_path / "include"
    helper = include / "backend" / "rdma" / "rdma_completion_kernel.h"
    helper.parent.mkdir(parents=True)
    helper.write_text("// helper revision one\n")
    source = tmp_path / "entry.cpp"
    source.write_text('#include "backend/rdma/rdma_completion_kernel.h"\n')
    kernel = {**_kernel(source, "aiv", 0), "external": False, "code_name": "entry"}
    flags = ["-DPTO_RDMA_SUPPORTED", "-DPTO_RDMA_BACKEND_IN_DIE_SUPPORTED"]
    compiler = _Compiler(runtime_include_dirs=[str(include)])
    compiler.sdk = SimpleNamespace(incore_compile_cache_token=lambda core_type: {"flags": tuple(flags)})

    def key():
        return device_runner._kernel_cache_file(tmp_path, kernel, "a2a3", "isa", "runtime", compiler)

    first = key()
    helper.write_text("// helper revision two\n")
    second = key()
    # Existing binary-context revision checks invalidate runtime/PTO-ISA updates.
    assert first == second
    flags.append("-DSDK_BUILD_VARIANT")
    assert second != key()


def test_rdma_generated_sidecar_cannot_bypass_sdk_flags(tmp_path, device_runner, device_elf, monkeypatch):
    source = tmp_path / "entry.cpp"
    source.write_text("// generated RDMA kernel\n")
    kernel = {**_kernel(source, "aiv", 0), "external": False, "code_name": "entry"}
    compiler = _Compiler()
    flags = ["-DPTO_RDMA_SUPPORTED", "-DPTO_RDMA_BACKEND_IN_DIE_SUPPORTED"]
    compiler.sdk = SimpleNamespace(incore_compile_cache_token=lambda core_type: {"flags": flags})
    # A legacy sidecar carries no proof of the current SDK compile options.
    sidecar = source.with_name(f"{source.stem}_{device_runner._generated_cache_identity(kernel)}.o")
    stale = device_elf(text=b"stale RDMA object")
    sidecar.write_bytes(stale)
    source.with_suffix(".o").write_bytes(stale)
    monkeypatch.setattr(device_runner._device_image, "validate_device_entry", lambda raw: None)
    monkeypatch.setattr(device_runner._device_image, "extract_device_text", lambda raw: raw)
    device_runner._compile_single_kernel(kernel, compiler, "a2a3", "isa", "runtime")
    assert len(compiler.calls) == 1
    keyed = list(tmp_path.glob("entry_*_options_*.o"))
    assert len(keyed) == 1
    # The matching options must hit the keyed object before we remove IN_DIE.
    device_runner._compile_single_kernel(kernel, compiler, "a2a3", "isa", "runtime")
    assert len(compiler.calls) == 1
    flags.pop()

    def disabled_sdk(*args, **kwargs):
        raise RuntimeError("A3 RDMA kernels require the PTO IN_DIE backend")

    monkeypatch.setattr(compiler, "compile_incore", disabled_sdk)
    with pytest.raises(RuntimeError, match="IN_DIE backend"):
        device_runner._compile_single_kernel(kernel, compiler, "a2a3", "isa", "runtime")
    assert keyed[0].is_file() and source.with_suffix(".o").read_bytes() == stale


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
