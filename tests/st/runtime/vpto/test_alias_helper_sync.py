# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Distinct captured Tile views through production outlining and persistent A5.

No generated-source rewriting: the helper must recover a common UB base from
the planner while the adapter retains the separate Tile effects.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pypto.language as pl
import pytest
import torch
from pypto import CacheConfig
from pypto.backend import BackendType
from pypto.backend._ptoas_locate import find_ptoas_binary
from pypto.backend.pto_backend import _check_ptoas_version
from pypto.runtime import ExecutionMode, RunConfig, _vpto
from test_tile_helper_sync import _record_compilation

_ST_DIR = Path(__file__).resolve().parents[2]
if str(_ST_DIR) not in sys.path:
    sys.path.insert(0, str(_ST_DIR))

from harness import st  # noqa: E402

pytestmark = pytest.mark.platforms("a5", reason="VPTO helpers require the A5 AIV backend")

STATIC_CASES = [(kind, offset) for kind in ("wr", "rw", "ww") for offset in (0, 32, 64, 128)]
_STATIC_REPEATS = 10

MASK_LENGTHS = (-1, 0, 1, 7, 8, 9, 31, 32, 33, 63, 64, 65, 127, 128, 1023, 1024)
COMPLEX_CASES = (
    [(kind, offset, False, False) for kind in ("wr", "rw", "ww") for offset in (0, 8, 32, 56, 64, 96)]
    + [(kind, 32, True, False) for kind in ("wr", "rw", "ww")]
    + [("chain", offset, False, False) for offset in (8, 32, 64)]
    + [("ww", offset, False, True) for offset in (0, 32, 64)]
)
EXTENDED_CASES = [("ww", 32, True, True), ("triangle", 32, False, False), ("triangle", 64, False, False)]


def _available_ptoas() -> str | None:
    ptoas = find_ptoas_binary()
    if ptoas is None:
        return None
    try:
        _check_ptoas_version(ptoas)
    except RuntimeError:
        return None
    return ptoas


def _export_helper_llvm(ptoas: str, helper_source: Path) -> str:
    flags = _vpto.ptoas_flags_for_source(helper_source.read_text(), emit_llvm=True)
    with tempfile.TemporaryDirectory(prefix="pypto_alias_ll_") as tmp:
        llvm_path = Path(tmp) / "diagnostic.ll"
        result = subprocess.run(
            [ptoas, str(helper_source), *flags, "-o", str(llvm_path)],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        assert result.returncode == 0, (
            f"ptoas diagnostic LLVM export failed:\n{result.stdout}\n{result.stderr}"
        )
        return llvm_path.read_text()


def _disassemble_elf(objdump: Path, elf_path: Path, *, no_raw: bool = False) -> str:
    cmd = [str(objdump), "-d", "-r"]
    if no_raw:
        cmd.append("--no-show-raw-insn")
    cmd.append(str(elf_path))
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
    assert result.returncode == 0, f"llvm-objdump failed:\n{result.stdout}\n{result.stderr}"
    return result.stdout


def _check_static_disassembly(disassembly: str, kind: str, offset: int, filename: str) -> list[str]:
    expected_kind = {"wr": "VST_VLD", "rw": "VLD_VST", "ww": "VST_VST"}[kind]
    expected = [expected_kind] if offset < 64 else []
    barriers = re.findall(r"\bSMEM_BAR\.([A-Z_]+)", disassembly)
    if offset == 0 and kind in ("wr", "ww") and not barriers:
        # A missing barrier is valid if the same-address load was forwarded (WR)
        # or the overwritten store was removed (WW). Padding after SEND can decode as VST.
        thread = re.search(r"<[^<>\n]+\.thread>:\n([^<]*?)\bSEND\b", disassembly)
        assert thread is not None, (kind, offset, filename)
        accesses = re.findall(r"(?m)^\s*[0-9a-f]+:[ \t]+(VLD|VST)", thread[1])
        expected_stores = 2 if kind == "wr" else 1
        assert accesses == ["VST"] * expected_stores, (kind, offset, filename, accesses)
    else:
        assert barriers == expected, (kind, offset, filename, barriers)
    return barriers


def _alias_disassembly(work_dir: Path, source: Path, *, no_raw: bool = False) -> tuple[str, str]:
    """Check the unlinked helper as well as the exact image used for dispatch."""
    from pypto.runtime.kernel_compiler import KernelCompiler  # noqa: PLC0415

    objdump = Path(os.environ["ASCEND_HOME_PATH"]) / "bin/llvm-objdump"
    (image,) = (work_dir / "cache").glob("incore_*.bin")
    # Stage 1 retains the linked image but discards the temporary helper object.
    compiler = KernelCompiler("a5")
    with tempfile.TemporaryDirectory() as tmp:
        (obj,) = compiler._compile_vpto_helpers((str(source),), Path(tmp))
        return (
            _disassemble_elf(objdump, obj, no_raw=no_raw),
            _disassemble_elf(objdump, image, no_raw=no_raw),
        )


def _static_body(kind: str, offset: int):
    if kind == "wr":

        @pl.jit.incore
        def body(
            out: pl.InOut[pl.Tensor[[1, 320], pl.FP32]],
            first: pl.Scalar[pl.FP32],
            second: pl.Scalar[pl.FP32],
        ) -> pl.Tensor[[1, 320], pl.FP32]:
            a = pl.load(out, [0, 0], [1, 320], target_memory=pl.MemorySpace.Vec)
            left = pl.reshape(pl.slice(a, [1, 64], [0, 0]), [64])
            right = pl.reshape(pl.slice(a, [1, 64], [0, offset]), [64])
            saved = pl.reshape(pl.slice(a, [1, 64], [0, 256]), [64])
            with pl.reg_scope():
                x = pl.reg.broadcast(first, lanes=64, dtype=pl.FP32)
                left = pl.reg.store(left, offset=0, value=x)
                y = pl.reg.load(right, offset=0, lanes=64)
                saved = pl.reg.store(saved, offset=0, value=y)
            pl.store(a, [0, 0], out)
            return out

    elif kind == "rw":

        @pl.jit.incore
        def body(
            out: pl.InOut[pl.Tensor[[1, 320], pl.FP32]],
            first: pl.Scalar[pl.FP32],
            second: pl.Scalar[pl.FP32],
        ) -> pl.Tensor[[1, 320], pl.FP32]:
            a = pl.load(out, [0, 0], [1, 320], target_memory=pl.MemorySpace.Vec)
            left = pl.reshape(pl.slice(a, [1, 64], [0, 0]), [64])
            right = pl.reshape(pl.slice(a, [1, 64], [0, offset]), [64])
            saved = pl.reshape(pl.slice(a, [1, 64], [0, 256]), [64])
            with pl.reg_scope():
                y = pl.reg.load(left, offset=0, lanes=64)
                x = pl.reg.broadcast(first, lanes=64, dtype=pl.FP32)
                right = pl.reg.store(right, offset=0, value=x)
                saved = pl.reg.store(saved, offset=0, value=y)
            pl.store(a, [0, 0], out)
            return out

    elif kind == "ww":

        @pl.jit.incore
        def body(
            out: pl.InOut[pl.Tensor[[1, 320], pl.FP32]],
            first: pl.Scalar[pl.FP32],
            second: pl.Scalar[pl.FP32],
        ) -> pl.Tensor[[1, 320], pl.FP32]:
            a = pl.load(out, [0, 0], [1, 320], target_memory=pl.MemorySpace.Vec)
            left = pl.reshape(pl.slice(a, [1, 64], [0, 0]), [64])
            right = pl.reshape(pl.slice(a, [1, 64], [0, offset]), [64])
            with pl.reg_scope():
                x = pl.reg.broadcast(first, lanes=64, dtype=pl.FP32)
                y = pl.reg.broadcast(second, lanes=64, dtype=pl.FP32)
                left = pl.reg.store(left, offset=0, value=x)
                right = pl.reg.store(right, offset=0, value=y)
            pl.store(a, [0, 0], out)
            return out

    else:
        raise ValueError(f"Unsupported hazard kind: {kind}")
    return body


def _static_program(kind: str, offset: int):
    body = _static_body(kind, offset)

    @pl.jit
    def dispatch(
        out: pl.InOut[pl.Tensor[[1, 384], pl.FP32]],
        first: pl.Scalar[pl.FP32],
        second: pl.Scalar[pl.FP32],
    ) -> pl.Tensor[[1, 384], pl.FP32]:
        view = pl.slice(out, [1, 320], [0, 32])
        result = body(view, first, second)
        out = pl.assemble(out, result, [0, 32])
        return out

    return dispatch


def _triangle_body(left_offset: int, right_offset: int):
    @pl.jit.incore
    def body(
        out: pl.InOut[pl.Tensor[[1, 640], pl.FP32]],
        first: pl.Scalar[pl.FP32],
        second: pl.Scalar[pl.FP32],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 640], pl.FP32]:
        a = pl.load(out, [0, 0], [1, 640], target_memory=pl.MemorySpace.Vec)
        outer = pl.slice(a, [1, 576], [0, 64])
        left = pl.reshape(pl.slice(outer, [1, 64], [0, left_offset]), [64])
        right = pl.reshape(pl.slice(outer, [1, 64], [0, right_offset]), [64])
        third = pl.reshape(pl.slice(outer, [1, 64], [0, 16]), [64])
        saved = pl.reshape(pl.slice(outer, [1, 64], [0, 256]), [64])
        saved2 = pl.reshape(pl.slice(outer, [1, 64], [0, 384]), [64])
        saved3 = pl.reshape(pl.slice(outer, [1, 64], [0, 512]), [64])
        with pl.reg_scope():
            index = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
            limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
            seed = pl.reg.full_mask(lanes=64)
            prefix = pl.reg.compare(index, limit, seed, predicate="lt")
            x = pl.reg.broadcast(first, lanes=64, dtype=pl.FP32)
            suffix = pl.reg.compare(index, limit, seed, predicate="ge")
            y = pl.reg.broadcast(second, lanes=64, dtype=pl.FP32)
            old = pl.reg.load(right, offset=0, lanes=64)
            left = pl.reg.store(left, offset=0, value=x, mask=prefix)
            middle = pl.reg.load(right, offset=0, lanes=64)
            right = pl.reg.store(right, offset=0, value=y, mask=prefix)
            after = pl.reg.load(third, offset=0, lanes=64)
            third = pl.reg.store(third, offset=0, value=x, mask=suffix)
            saved = pl.reg.store(saved, offset=0, value=old)
            saved2 = pl.reg.store(saved2, offset=0, value=middle)
            saved3 = pl.reg.store(saved3, offset=0, value=after)
        pl.store(a, [0, 0], out)
        return out

    return body


def _complex_body(kind: str, offset: int, reverse: bool, split: bool):
    left_offset, right_offset = (offset, 0) if reverse else (0, offset)
    second_predicate = "ge" if split else "lt"
    if kind == "wr":

        @pl.jit.incore
        def body(
            out: pl.InOut[pl.Tensor[[1, 640], pl.FP32]],
            first: pl.Scalar[pl.FP32],
            second: pl.Scalar[pl.FP32],
            n: pl.Scalar[pl.INT32],
        ) -> pl.Tensor[[1, 640], pl.FP32]:
            a = pl.load(out, [0, 0], [1, 640], target_memory=pl.MemorySpace.Vec)
            outer = pl.slice(a, [1, 576], [0, 64])
            left = pl.reshape(pl.slice(outer, [1, 64], [0, left_offset]), [64])
            right = pl.reshape(pl.slice(outer, [1, 64], [0, right_offset]), [64])
            saved = pl.reshape(pl.slice(outer, [1, 64], [0, 256]), [64])
            with pl.reg_scope():
                index = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
                limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
                seed = pl.reg.full_mask(lanes=64)
                prefix = pl.reg.compare(index, limit, seed, predicate="lt")
                x = pl.reg.broadcast(first, lanes=64, dtype=pl.FP32)
                left = pl.reg.store(left, offset=0, value=x, mask=prefix)
                y = pl.reg.load(right, offset=0, lanes=64)
                saved = pl.reg.store(saved, offset=0, value=y)
            pl.store(a, [0, 0], out)
            return out

    elif kind == "rw":

        @pl.jit.incore
        def body(
            out: pl.InOut[pl.Tensor[[1, 640], pl.FP32]],
            first: pl.Scalar[pl.FP32],
            second: pl.Scalar[pl.FP32],
            n: pl.Scalar[pl.INT32],
        ) -> pl.Tensor[[1, 640], pl.FP32]:
            a = pl.load(out, [0, 0], [1, 640], target_memory=pl.MemorySpace.Vec)
            outer = pl.slice(a, [1, 576], [0, 64])
            left = pl.reshape(pl.slice(outer, [1, 64], [0, left_offset]), [64])
            right = pl.reshape(pl.slice(outer, [1, 64], [0, right_offset]), [64])
            saved = pl.reshape(pl.slice(outer, [1, 64], [0, 256]), [64])
            with pl.reg_scope():
                index = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
                limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
                seed = pl.reg.full_mask(lanes=64)
                prefix = pl.reg.compare(index, limit, seed, predicate="lt")
                x = pl.reg.broadcast(first, lanes=64, dtype=pl.FP32)
                y = pl.reg.load(left, offset=0, lanes=64)
                right = pl.reg.store(right, offset=0, value=x, mask=prefix)
                saved = pl.reg.store(saved, offset=0, value=y)
            pl.store(a, [0, 0], out)
            return out

    elif kind == "ww":

        @pl.jit.incore
        def body(
            out: pl.InOut[pl.Tensor[[1, 640], pl.FP32]],
            first: pl.Scalar[pl.FP32],
            second: pl.Scalar[pl.FP32],
            n: pl.Scalar[pl.INT32],
        ) -> pl.Tensor[[1, 640], pl.FP32]:
            a = pl.load(out, [0, 0], [1, 640], target_memory=pl.MemorySpace.Vec)
            outer = pl.slice(a, [1, 576], [0, 64])
            left = pl.reshape(pl.slice(outer, [1, 64], [0, left_offset]), [64])
            right = pl.reshape(pl.slice(outer, [1, 64], [0, right_offset]), [64])
            with pl.reg_scope():
                index = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
                limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
                seed = pl.reg.full_mask(lanes=64)
                prefix = pl.reg.compare(index, limit, seed, predicate="lt")
                x = pl.reg.broadcast(first, lanes=64, dtype=pl.FP32)
                other_mask = pl.reg.compare(index, limit, seed, predicate=second_predicate)
                y = pl.reg.broadcast(second, lanes=64, dtype=pl.FP32)
                left = pl.reg.store(left, offset=0, value=x, mask=prefix)
                right = pl.reg.store(right, offset=0, value=y, mask=other_mask)
            pl.store(a, [0, 0], out)
            return out

    elif kind == "chain":

        @pl.jit.incore
        def body(
            out: pl.InOut[pl.Tensor[[1, 640], pl.FP32]],
            first: pl.Scalar[pl.FP32],
            second: pl.Scalar[pl.FP32],
            n: pl.Scalar[pl.INT32],
        ) -> pl.Tensor[[1, 640], pl.FP32]:
            a = pl.load(out, [0, 0], [1, 640], target_memory=pl.MemorySpace.Vec)
            outer = pl.slice(a, [1, 576], [0, 64])
            left = pl.reshape(pl.slice(outer, [1, 64], [0, left_offset]), [64])
            right = pl.reshape(pl.slice(outer, [1, 64], [0, right_offset]), [64])
            saved = pl.reshape(pl.slice(outer, [1, 64], [0, 256]), [64])
            saved2 = pl.reshape(pl.slice(outer, [1, 64], [0, 384]), [64])
            saved3 = pl.reshape(pl.slice(outer, [1, 64], [0, 512]), [64])
            with pl.reg_scope():
                index = pl.reg.index_gen(0, lanes=64, dtype=pl.INT32)
                limit = pl.reg.broadcast(n, lanes=64, dtype=pl.INT32)
                seed = pl.reg.full_mask(lanes=64)
                prefix = pl.reg.compare(index, limit, seed, predicate="lt")
                x = pl.reg.broadcast(first, lanes=64, dtype=pl.FP32)
                suffix = pl.reg.compare(index, limit, seed, predicate="ge")
                y = pl.reg.broadcast(second, lanes=64, dtype=pl.FP32)
                old = pl.reg.load(right, offset=0, lanes=64)
                left = pl.reg.store(left, offset=0, value=x, mask=prefix)
                middle = pl.reg.load(right, offset=0, lanes=64)
                right = pl.reg.store(right, offset=0, value=y, mask=prefix)
                after = pl.reg.load(left, offset=0, lanes=64)
                left = pl.reg.store(left, offset=0, value=y, mask=suffix)
                saved = pl.reg.store(saved, offset=0, value=old)
                saved2 = pl.reg.store(saved2, offset=0, value=middle)
                saved3 = pl.reg.store(saved3, offset=0, value=after)
            pl.store(a, [0, 0], out)
            return out

    elif kind == "triangle":
        body = _triangle_body(left_offset, right_offset)

    else:
        raise ValueError(kind)
    return body


def _masked_program(kind: str, offset: int, reverse: bool, split: bool):
    body = _complex_body(kind, offset, reverse, split)

    @pl.jit
    def dispatch(
        out: pl.InOut[pl.Tensor[[1, 704], pl.FP32]],
        first: pl.Scalar[pl.FP32],
        second: pl.Scalar[pl.FP32],
        n: pl.Scalar[pl.INT32],
    ) -> pl.Tensor[[1, 704], pl.FP32]:
        view = pl.slice(out, [1, 640], [0, 32])
        updated = body(view, first, second, n)
        out = pl.assemble(out, updated, [0, 32])
        return out

    return dispatch


def _complex_expected(out, kind, offset, reverse, split, first, second, n):
    expected = out.clone()
    view = expected[:, 32:672]
    left_offset, right_offset = (offset, 0) if reverse else (0, offset)
    left = view[:, 64 + left_offset : 128 + left_offset]
    right = view[:, 64 + right_offset : 128 + right_offset]
    count = max(0, min(n, 64))
    if kind == "wr":
        left[:, :count] = first
        view[:, 320:384] = right.clone()
    elif kind == "rw":
        old = left.clone()
        right[:, :count] = first
        view[:, 320:384] = old
    elif kind == "ww":
        left[:, :count] = first
        if split:
            right[:, count:] = second
        else:
            right[:, :count] = second
    else:
        old = right.clone()
        left[:, :count] = first
        middle = right.clone()
        right[:, :count] = second
        if kind == "triangle":
            third = view[:, 80:144]
            after = third.clone()
            third[:, count:] = first
        else:
            after = left.clone()
            left[:, count:] = second
        view[:, 320:384] = old
        view[:, 448:512] = middle
        view[:, 576:640] = after
    return expected


def _audit_static_alias_artifact(work_dir: Path, kind: str, offset: int, *, codegen_only: bool) -> None:
    manifest = json.loads((work_dir / "vpto/body/manifest.json").read_text())
    helper = manifest["helpers"][0]
    assert manifest["schema_version"] == 5
    assert helper["parameter_types"].count("!pto.ptr<f32, ub>") == 1
    expected_offsets = [0, offset * 4] + ([1024] if kind != "ww" else [])
    assert helper["capture_byte_offsets"][: len(expected_offsets)] == expected_offsets
    assert len([e for e in helper["parameter_effects"] if e != "none"]) == len(expected_offsets)

    ptoas = _available_ptoas()
    if ptoas is None:
        assert codegen_only, "A5 alias validation requires PTOAS"
        return
    helper_path = work_dir / "vpto/body" / helper["source"]
    llvm = _export_helper_llvm(ptoas, helper_path)
    barriers = [line.strip() for line in llvm.splitlines() if "call " in line and "mem.bar" in line]
    assert len(barriers) == (1 if offset < 64 else 0), (kind, offset, barriers)

    if not codegen_only:
        obj, image = _alias_disassembly(work_dir, helper_path, no_raw=True)
        assert _check_static_disassembly(obj, kind, offset, "vpto_0.o") == _check_static_disassembly(
            image, kind, offset, "kernel.elf"
        )


def _audit_masked_alias_artifact(
    work_dir: Path, kind: str, offset: int, *, name: str, codegen_only: bool
) -> None:
    helper = json.loads((work_dir / "vpto/body/manifest.json").read_text())["helpers"][0]
    memory_offsets = [
        b
        for b, effect in zip(helper["capture_byte_offsets"], helper["parameter_effects"], strict=True)
        if effect != "none"
    ]
    assert helper["parameter_types"].count("!pto.ptr<f32, ub>") == 1
    expected_offsets = {0, offset * 4}
    if kind != "ww":
        expected_offsets.add(256 * 4)
    if kind in ("chain", "triangle"):
        expected_offsets.update((384 * 4, 512 * 4))
    if kind == "triangle":
        expected_offsets.add(16 * 4)
    assert set(memory_offsets) == expected_offsets, (name, memory_offsets)

    ptoas = _available_ptoas()
    if ptoas is None:
        assert codegen_only, "A5 alias validation requires PTOAS"
        return
    helper_path = work_dir / "vpto/body" / helper["source"]
    llvm = _export_helper_llvm(ptoas, helper_path)
    barriers = re.findall(r"call void @llvm\.hivm\.mem\.bar\.([a-z.]+)\(\)", llvm)
    if kind not in ("chain", "triangle"):
        assert len(barriers) == (1 if offset < 64 else 0), (name, barriers)
    else:
        expected = ["vld.vst", "vst.vld", "vld.vst"]
        if offset < 64:
            expected = ["vld.vst", "vst.vld", *expected]
        assert barriers == expected, (name, barriers)

    if not codegen_only:
        for disassembly in _alias_disassembly(work_dir, helper_path):
            observed = re.findall(r"\bSMEM_BAR\.([A-Z_]+)", disassembly)
            if kind not in ("chain", "triangle") and offset >= 64:
                assert not observed, (name, observed)
            assert observed == [bar.upper().replace(".", "_") for bar in barriers], (name, observed, barriers)


_STATIC_CASE_SPECS = {f"static_alias_{kind}_{offset}": (kind, offset) for kind, offset in STATIC_CASES}
_COMPLEX_CASE_SPECS = {
    f"complex_alias_{kind}_{offset}_rev{int(reverse)}_split{int(split)}": (kind, offset, reverse, split)
    for kind, offset, reverse, split in COMPLEX_CASES
}
_EXTENDED_CASE_SPECS = {
    f"extended_alias_{kind}_{offset}_rev{int(reverse)}_split{int(split)}": (kind, offset, reverse, split)
    for kind, offset, reverse, split in EXTENDED_CASES
}


@pytest.mark.stages("compile")
@st.cases(*[st.case(_static_program(*spec), name=name) for name, spec in _STATIC_CASE_SPECS.items()])
def test_static_alias_onboard(case_run: st.CaseRun, vpto_worker) -> None:
    kind, offset = _STATIC_CASE_SPECS[case_run.case.name]
    _audit_static_alias_artifact(case_run.work_dir, kind, offset, codegen_only=vpto_worker is None)
    if vpto_worker is None:
        return
    handle = vpto_worker.register(case_run.compiled)
    for repeat in range(_STATIC_REPEATS):
        out = torch.arange(384, dtype=torch.float32).reshape(1, 384) + repeat * 100
        out[:, :32] = -777
        out[:, 352:] = -888
        expected = out.clone()
        view = expected[:, 32:352]
        first, second = float(1000 + repeat), float(-2000 - repeat)
        if kind == "wr":
            view[:, :64] = first
            view[:, 256:320] = view[:, offset : offset + 64].clone()
        elif kind == "rw":
            old = view[:, :64].clone()
            view[:, offset : offset + 64] = first
            view[:, 256:320] = old
        else:
            view[:, :64] = first
            view[:, offset : offset + 64] = second
        handle(out, first, second)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


def _run_masked_alias(case_run: st.CaseRun, worker, spec: tuple[str, int, bool, bool]) -> None:
    kind, offset, reverse, split = spec
    _audit_masked_alias_artifact(
        case_run.work_dir, kind, offset, name=case_run.case.name, codegen_only=worker is None
    )
    if worker is None:
        return
    handle = worker.register(case_run.compiled)
    for repeat in range(3):
        for n in MASK_LENGTHS:
            out = torch.arange(704, dtype=torch.float32).reshape(1, 704) + repeat * 100
            out[:, :32] = -777
            out[:, 672:] = -888
            first, second = float(1000 + repeat), float(-2000 - repeat)
            expected = _complex_expected(out, kind, offset, reverse, split, first, second, n)
            handle(out, first, second, n)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.stages("compile")
@st.cases(*[st.case(_masked_program(*spec), name=name) for name, spec in _COMPLEX_CASE_SPECS.items()])
def test_complex_masked_alias_onboard(case_run: st.CaseRun, vpto_worker) -> None:
    _run_masked_alias(case_run, vpto_worker, _COMPLEX_CASE_SPECS[case_run.case.name])


@pytest.mark.stages("compile")
@st.cases(*[st.case(_masked_program(*spec), name=name) for name, spec in _EXTENDED_CASE_SPECS.items()])
def test_extended_masked_alias_onboard(case_run: st.CaseRun, vpto_worker) -> None:
    _run_masked_alias(case_run, vpto_worker, _EXTENDED_CASE_SPECS[case_run.case.name])


@pytest.mark.ci_unscheduled(
    tier="manual",
    reason="host compiler preflight; covered on hardware by test_complex_masked_alias_onboard",
)
@pytest.mark.skipif(
    os.environ.get("PYPTO_RUN_VPTO_ALIAS_VALIDATION") != "1", reason="Opt in to A5 compiler validation"
)
@pytest.mark.parametrize(
    "case",
    [
        ("wr", 8, False, False),
        ("rw", 32, True, False),
        ("ww", 0, False, True),
        ("chain", 32, False, False),
        ("triangle", 32, False, False),
        ("triangle", 64, False, False),
    ],
)
def test_complex_masked_alias_compilation(case: tuple[str, int, bool, bool]) -> None:
    output = Path(os.environ["PYPTO_VPTO_ALIAS_OUTPUT"]) / ("preflight-" + "-".join(map(str, case)))
    compiled = _masked_program(*case).compile(
        config=RunConfig(
            backend_type=BackendType.Ascend950,
            execution_mode=ExecutionMode.ONBOARD,
            cache_config=CacheConfig(enabled=False),
            save_kernels_dir=str(output / "artifact"),
            dump_passes=True,
        )
    )
    with _record_compilation(output / "objects") as calls:
        compiled.load()
        assert len(calls) == 1
    assert (output / "objects/compilation-1/kernel.elf").stat().st_size > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
