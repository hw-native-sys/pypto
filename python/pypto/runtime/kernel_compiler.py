# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""PyPTO-owned kernel builds using metadata from the installed Simpler SDK.

The current SDK exposes discovery on its KernelCompiler object. We consume
only its toolchain/include/source queries; no SDK compile method runs here.
Commands, temporary outputs, linking and returned bytes belong to PyPTO.
"""

import hashlib
import importlib.util
import logging
import math
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

from pypto._environment import inline_vf_enabled, toolchain_probe_env
from pypto._external_source import pto_isa_include_dirs
from pypto.backend._ptoas_buffer_sync import resolve_buffer_id_flags
from pypto.backend._ptoas_locate import check_ptoas_version, find_ptoas_binary

from . import _device_image, _stack_usage, _vpto

# `check_runtime_pin()` has to run before the simpler imports it guards, so the imports
# below are deliberately not at the top of the file (E402 is ignored in pyproject.toml).
from .runtime_pin import check_runtime_pin

# The same guard `task_interface` applies, for the same reason: simpler_setup's compile
# paths and toolchain tables move with the revision too. Cached, so this second call is free.
check_runtime_pin()

# Simpler is an optional build dependency, absent from compiler-only type-check environments.
from simpler_setup import KernelCompiler as _SimplerCompilerSDK
from simpler_setup.compile_paths import compiler_visible_path
from simpler_setup.toolchain import GxxToolchain

logger = logging.getLogger(__name__)

# LLD otherwise warns and uses address zero for a missing entry. With .text
# starting at zero, that fallback would also pass the ELF offset check.
_REQUIRE_ENTRY = 'ASSERT(DEFINED(kernel_entry), "missing kernel_entry")'


class KernelCompiler:
    """Build program binaries without initializing or submitting to a Worker."""

    _sanitizers = ""

    def __init__(self, platform: str = "a2a3", *, inline_vf: bool | None = None):
        """Load SDK metadata and the per-process compiler timeout in seconds.

        ``PYPTO_COMPILER_TIMEOUT`` defaults to 900 seconds and must be positive
        and finite. Invalid configuration raises ``ValueError`` before SDK setup.
        """
        timeout = os.environ.get("PYPTO_COMPILER_TIMEOUT", "900")
        try:
            self._timeout_s = float(timeout)
        except ValueError as exc:
            raise ValueError(
                f"PYPTO_COMPILER_TIMEOUT must be positive finite seconds, got {timeout!r}"
            ) from exc
        if not math.isfinite(self._timeout_s) or self._timeout_s <= 0:
            raise ValueError(f"PYPTO_COMPILER_TIMEOUT must be positive finite seconds, got {timeout!r}")
        self.platform = platform
        self._inline_vf = inline_vf_enabled(platform) if inline_vf is None else platform == "a5" and inline_vf
        self.sdk = _SimplerCompilerSDK(platform)
        self._sanitizers = self._sanitizers or getattr(self.sdk, "_sanitizers", "")
        if self._sanitizers:
            self.sdk.host_gxx = GxxToolchain(prefer_g15=True)
            self.sdk._sanitizers = self._sanitizers
            if self.sdk.ccu is not None:
                self.sdk.ccu.host_toolchain = self.sdk.host_gxx
        self.project_root = self.sdk.project_root

    def get_incore_include_dirs(self) -> list[str]:
        """Return the SDK's shared kernel headers."""
        includes = self.sdk.get_incore_include_dirs()
        if not self.platform.endswith("sim"):
            includes = [*includes, *self.sdk.get_ascend_incore_include_dirs()]
        return includes

    def get_orchestration_cache_inputs(self, runtime_name: str) -> tuple[list[str], list[str]]:
        """Return the exact SDK headers and helper sources consumed by the build."""
        return self.sdk.get_orchestration_cache_inputs(runtime_name)

    def _orchestration_toolchain(self, runtime_name: str) -> Any:
        """Select the SDK toolchain for the runtime's orchestration target."""
        return self.sdk._orchestration_toolchain(runtime_name)

    def _sanitizer_flags(self, toolchain: Any) -> list[str]:
        """Return sanitizer options only for builds using a host toolchain."""
        if not self._sanitizers or not toolchain.is_host:
            return []
        return [f"-fsanitize={self._sanitizers}", "-fno-omit-frame-pointer", "-O1"]

    def _arch(self) -> str:
        """Map the configured platform to its runtime architecture directory."""
        if self.platform in ("a2a3", "a2a3sim"):
            return "a2a3"
        if self.platform in ("a5", "a5sim"):
            return "a5"
        raise ValueError(f"Unknown platform: {self.platform}")

    def get_kernel_include_dirs(self, runtime_name: str) -> list[str]:
        """Get include directories needed for incore kernel compilation.

        Reads ``build_config.py`` from the runtime directory to discover
        ``aicore`` include paths. Falls back to ``runtime/`` if no config
        exists. Always appends ``common/task_interface``.

        Args:
            runtime_name: Name of the runtime (e.g., ``"tensormap_and_ringbuffer"``).

        Returns:
            List of absolute include directory paths.
        """
        runtime_base_dir = self.project_root / "src" / self._arch() / "runtime" / runtime_name
        include_dirs: list[str] = []

        build_config_path = runtime_base_dir / "build_config.py"
        if build_config_path.is_file():
            spec = importlib.util.spec_from_file_location("build_config", str(build_config_path))
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                aicore_cfg = mod.BUILD_CONFIG.get("aicore", {})
                for p in aicore_cfg.get("include_dirs", []):
                    include_dirs.append(str(runtime_base_dir / p))
        else:
            include_dirs.append(str(runtime_base_dir / "runtime"))
        include_dirs.append(str(self.project_root / "src" / "common"))
        include_dirs.append(str(self.project_root / "src" / "common" / "task_interface"))

        return include_dirs

    @staticmethod
    def _source_path(source_path: str) -> Path:
        """Resolve a build input and reject missing source files."""
        source = Path(source_path).absolute()
        if not source.is_file():
            raise FileNotFoundError(f"Source file not found: {source}")
        return source

    @staticmethod
    def _include_flags(include_dirs: list[str]) -> list[str]:
        """Translate include directories to paths visible to the SDK compiler."""
        return [f"-I{compiler_visible_path(Path(path).absolute())}" for path in include_dirs]

    def _run(self, cmd: list[str], output: Path, label: str, *, env: dict[str, str] | None = None) -> bytes:
        """Run a bounded compiler process and return its nonempty binary output."""
        logger.debug(f"[{label}] Command: {cmd}")
        try:
            result = subprocess.run(
                cmd,
                cwd=self.project_root,
                capture_output=True,
                text=True,
                check=False,
                timeout=self._timeout_s,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            raise RuntimeError(f"{label}: compiler timed out after {self._timeout_s:g} seconds") from exc
        except OSError as exc:
            raise RuntimeError(f"{label}: cannot run compiler {cmd[0]!r}: {exc}") from exc
        if result.returncode:
            raise RuntimeError(
                f"{label} compilation failed with exit code {result.returncode}:\n{result.stderr}"
            )
        if not output.is_file() or output.stat().st_size == 0:
            raise RuntimeError(f"{label}: compiler produced no binary at {output}")
        return output.read_bytes()

    def compile_incore(
        self,
        source_path: str,
        core_type: str = "aiv",
        pto_isa_root: str | None = None,
        runtime_name: str | None = None,
        extra_include_dirs: list[str] | None = None,
        build_dir: str | None = None,
        *,
        vpto_sources: list[str] | tuple[str, ...] | None = None,
        text_only: bool = False,
        _vpto_snapshot: tuple[str, ...] | None = None,
    ) -> bytes:
        """Compile a simulator SO or linked device ELF in a private build directory.

        SDK toolchains supply fixed target flags. PyPTO owns the invocation,
        output validation and cleanup, including failed compiles and links.
        ``build_dir`` optionally selects the parent for temporary build files.
        ``vpto_sources`` supplies A5 VF/SIMT or scalar GM access helpers. The device linker
        resolves references across the caller and helper objects before the
        persistent loader extracts .text. Set PYPTO_INLINE_VF=1 before creating
        the compiler to import generated A5 VF wrappers into the caller.
        ``text_only=True`` admits only A5 compiler-produced, static zero-stack
        callees. It discards unreachable sections and validates the final ELF
        and compiler stack report before returning bytes. It does not establish
        resource ownership, submission ordering or device completion semantics.
        """
        source = self._source_path(source_path)
        helpers = _vpto.source_paths(vpto_sources)
        if text_only and (self.platform != "a5" or helpers):
            raise ValueError("text_only requires platform='a5' without separately compiled VPTO helpers")
        if helpers:
            if _vpto_snapshot is None:
                _vpto_snapshot = _vpto.snapshot_sources(helpers)
            _vpto.validate_target(self.platform, core_type, helpers, _vpto_snapshot)
        if core_type not in ("aic", "aiv"):
            raise ValueError(f"Unknown core_type: {core_type!r}; expected 'aic' or 'aiv'")
        simulation = self.platform.endswith("sim")
        if not simulation and pto_isa_root is None:
            raise ValueError("pto_isa_root is required for incore compilation")
        toolchain = self.sdk.gxx15 if simulation else self.sdk.ccec
        assert toolchain is not None, f"SDK did not provide an incore toolchain for {self.platform}"
        # Simpler adds architecture-specific RDMA defines and simulator metadata
        # on top of the bare toolchain flags.
        token = self.sdk.incore_compile_cache_token(core_type)
        compile_flags = cast("list[str]", token["flags"])
        if pto_isa_root is None:
            from simpler_setup.pto_isa import ensure_pto_isa_root  # noqa: PLC0415

            pto_isa_root = ensure_pto_isa_root()
        includes = [str(path) for path in pto_isa_include_dirs(pto_isa_root, self.platform)]
        includes.extend(self.get_incore_include_dirs())
        if runtime_name is not None:
            includes.extend(self.get_kernel_include_dirs(runtime_name))
        includes.extend(extra_include_dirs or [])
        with tempfile.TemporaryDirectory(prefix="pypto-incore-", dir=build_dir) as directory:
            output = Path(directory).absolute() / ("kernel.so" if simulation else "kernel.o")
            cmd = [
                toolchain.cxx_path,
                *compile_flags,
                # CCEC otherwise keeps a frame-pointer save around VF calls even
                # without spills. Still require compiler evidence of zero stack.
                *(("-fdata-sections", "-fstack-usage", "-fomit-frame-pointer") if text_only else ()),
                *self._sanitizer_flags(toolchain),
                # External kernels can also request SDK roots. Keep the first occurrence.
                *dict.fromkeys(self._include_flags(includes)),
                "-o",
                str(output),
                str(compiler_visible_path(source)),
            ]
            # Keep the original helper set for final ELF validation even when
            # every helper is imported and the linker sees only kernel.o.
            separate = helpers
            if self._inline_vf and helpers and _vpto_snapshot is not None:
                wrappers, separate, _vpto_snapshot = _vpto.partition_vf_helpers(helpers, _vpto_snapshot)
                if wrappers:
                    cmd[1:1] = self._inline_vf_args(wrappers, output.parent)
            binary = self._run(cmd, output, "Incore")
            if simulation:
                return binary
            assert self.sdk.ccec is not None, "Device linking requires the CCEC toolchain"
            linked = output.with_suffix(".elf")
            helper_objects = (
                self._compile_vpto_helpers(separate, output.parent, _vpto_snapshot, core_type)
                if separate
                else []
            )
            # The loader starts at offset zero. Use the same section order as
            # Simpler for every hardware caller, including those with helpers.
            linker = cast("dict[str, object]", token["linker"])
            script = output.parent / "incore.ld"
            script.write_text(f"{linker['script']}\n{_REQUIRE_ENTRY}\n", encoding="utf-8")
            link_flags = [*cast("list[str]", linker["flags"]), "-T", str(script)]
            if text_only:
                # CANN headers may define unused allocated data (g_tilingKey).
                # GC removes only unreachable sections; it does not establish
                # whether surviving compiler metadata is needed by the loader.
                link_flags.append("--gc-sections")
            binary = self._run(
                [
                    self.sdk.ccec.linker_path,
                    *link_flags,
                    "-o",
                    str(linked),
                    str(output),
                    *(str(path) for path in helper_objects),
                ],
                linked,
                "Incore-link",
            )
            _device_image.validate_device_entry(binary)
            if helpers:
                _vpto.validate_device_image(binary)
            if text_only:
                functions = _device_image.validate_device_image(binary, entry_symbol="kernel_entry")
                _stack_usage.validate_stack_usage(output.with_suffix(".su"), functions)
            return binary

    def compile_ccu(self, source_path: str) -> bytes:
        """Build a native Host ELF using Simpler's complete CCU build metadata."""
        if self.platform != "a5":
            raise ValueError(f"Native CCU modules require a5, got {self.platform!r}")
        source = self._source_path(source_path)
        inputs = self.sdk.ccu_compile_cache_token()
        with tempfile.TemporaryDirectory(prefix="pypto-ccu-") as directory:
            root = Path(directory)
            (root / "ccu_manifest_identity.h").write_text(
                inputs["manifest_identity_header"], encoding="ascii"
            )
            output = root / "module.so"
            cmd = [
                inputs["cxx_path"],
                *inputs["compile_flags"],
                *self._include_flags([str(root), *inputs["include_dirs"]]),
                str(compiler_visible_path(source)),
                *inputs["link_flags"],
                *inputs["library_paths"],
                "-o",
                str(output),
            ]
            return self._run(cmd, output, "CCU")

    def _vpto_toolchain(self) -> tuple[str, str]:
        """Use the assembler selected by PyPTO and the SDK's matching Bisheng."""
        ptoas = find_ptoas_binary()
        if ptoas is None:
            raise FileNotFoundError("VPTO helpers require ptoas; set PTOAS_ROOT or add ptoas to PATH")
        # Discovery is relative to the caller's cwd; compiler subprocesses run
        # from the SDK project root. Preserve the selected launcher across both.
        ptoas = os.path.abspath(ptoas)
        check_ptoas_version(ptoas)
        assert self.sdk.ccec is not None
        bisheng = str(Path(self.sdk.ccec.cxx_path).with_name("bisheng"))
        return ptoas, bisheng

    def vpto_cache_identity(
        self, sources: tuple[str, ...], core_type: str, *, snapshot: tuple[str, ...] | None = None
    ) -> str:
        """Hash helper contents, lowering options, and the selected compiler versions.

        As with the JIT's PTOAS identity, published compiler versions are
        assumed immutable. Rebuilding a tool under an unchanged version is
        outside this version-based identity contract.
        """
        snapshots = snapshot if snapshot is not None else _vpto.snapshot_sources(sources)
        _vpto.validate_target(self.platform, core_type, sources, snapshots)
        effective_flags = tuple(
            _vpto.ptoas_flags_for_source(
                text, emit_llvm=self._inline_vf and _vpto.generated_vf_symbol(text) is not None
            )
            for text in snapshots
        )
        ptoas, bisheng = self._vpto_toolchain()
        result = subprocess.run(
            [bisheng, "--version"],
            env=toolchain_probe_env(),
            capture_output=True,
            text=True,
            check=True,
            timeout=self._timeout_s,
        )
        assert self.sdk.ccec is not None
        # Hash the exact snapshots later written to compiler inputs. Helpers are
        # self-contained PTO modules, with no C/C++ include closure.
        digest = hashlib.sha256()
        # SDK identity probes can contain process-specific loader diagnostics.
        # Only consume the build options here. Tool versions are probed above.
        token = self.sdk.incore_compile_cache_token(core_type)
        linker = cast("dict[str, object]", token["linker"])
        metadata = (
            "reg-auto-sync-v1",
            repr(effective_flags),
            "native-vf-and-simt-object-abi-v2",
            core_type,
            "scalar-device-function-abi-v1",
            _vpto.DEVICE_OBJECT_FLAG,
            repr(_vpto.SIMT_OBJECT_FLAGS),
            "reg-spill-policy-v1",
            "device-image-allocated-sections-v3",
            _vpto.REG_SPILL_GUARD_FLAG,
            "bisheng-memory-attrs-v1",
            check_ptoas_version(ptoas),
            result.stdout,
            result.stderr,
            repr(_vpto.PTOAS_FLAGS),
            repr(_vpto.DEVICE_FLAGS),
            repr(token["flags"]),
            repr(linker["flags"]),
            cast(str, linker["script"]),
            _REQUIRE_ENTRY,
        )
        for item in metadata:
            payload = item.encode()
            digest.update(len(payload).to_bytes(8, "little"))
            digest.update(payload)
        for source, text in zip(sources, snapshots, strict=True):
            for payload in (Path(source).name.encode(), text.encode()):
                digest.update(len(payload).to_bytes(8, "little"))
                digest.update(payload)
        return digest.hexdigest()

    def _inline_vf_args(self, wrappers: list[tuple[str, str]], directory: Path) -> list[str]:
        """Lower each scope with its own sync policy, then import the wrappers before AIV optimization."""
        ptoas, bisheng = self._vpto_toolchain()
        # The stack guard belongs to the entire Bisheng invocation. Do not
        # silently drop one scope's guard or impose it on an unguarded scope.
        guarded = {_vpto.REG_SPILL_DENY_MARKER in text.splitlines() for _, text in wrappers}
        if len(guarded) != 1:
            raise ValueError("PYPTO_INLINE_VF=1 requires one reg_spill policy per AIV kernel")
        modules: list[str] = []
        for index, (symbol, text) in enumerate(wrappers):
            source = directory / f"vf_{index}.pto"
            source.write_text(text)
            llvm = source.with_suffix(".ll")
            flags = _vpto.ptoas_flags_for_source(text, emit_llvm=True)
            ir = self._run([ptoas, str(source), *flags, "-o", str(llvm)], llvm, "VF lowering")
            llvm.write_text(_vpto.inline_vf_llvm(ir.decode(), symbol))
            modules.append(str(llvm))

        # CCEC imports binary bitcode. Use the SDK's llvm-link so its bitcode
        # version matches the caller compiler even with a host LLVM on PATH.
        link = str(Path(bisheng).with_name("llvm-link"))
        bitcode = directory / "vf.bc"
        self._run([link, *modules, "-o", str(bitcode)], bitcode, "VF bitcode link")
        args = ["-Xclang", "-mlink-builtin-bitcode", "-Xclang", str(bitcode)]
        if True in guarded:
            args.insert(0, _vpto.REG_SPILL_GUARD_FLAG)
        return args

    def _compile_vpto_helpers(
        self,
        sources: tuple[str, ...],
        directory: Path,
        snapshot: tuple[str, ...] | None = None,
        core_type: str = "aiv",
    ) -> list[Path]:
        """Keep all helper outputs in the caller's bounded, temporary build."""
        ptoas, bisheng = self._vpto_toolchain()
        objects: list[Path] = []
        snapshots = snapshot if snapshot is not None else _vpto.snapshot_sources(sources)
        for index, (path, source_text) in enumerate(zip(sources, snapshots, strict=True)):
            flags = _vpto.ptoas_flags_for_source(source_text)
            snapshot_path = directory / f"vpto_{index}.pto"
            snapshot_path.write_text(source_text)
            obj = directory / f"vpto_{index}.o"
            objects.append(obj)
            if _vpto.LLVM_IR_FLAG in flags:
                llvm = directory / f"vpto_{index}.ll"
                header = _vpto.device_callable_header(source_text)
                if header:
                    flags = tuple(resolve_buffer_id_flags(ptoas, snapshot_path, list(flags)))
                    if header.dump:
                        source = Path(path).resolve()
                        root = source.parents[2] if source.parent.parent.name == "vpto" else source.parent
                        dump_dir = root / "ptoas_passes" / source.parent.name / source.stem
                        dump_dir.mkdir(parents=True, exist_ok=True)
                        flags += ("--mlir-print-ir-after-all", f"--mlir-print-ir-tree-dir={dump_dir}")
                self._run([ptoas, str(snapshot_path), *flags, "-o", str(llvm)], llvm, "VPTO lowering")
                llvm_text = llvm.read_text()
                if header or not re.search(r"\basm\s", llvm_text):
                    device_flags = _vpto.DEVICE_FLAGS
                    if header:
                        llvm.write_text(_vpto.device_callable_llvm(llvm_text, header.symbol))
                        if core_type == "aic":
                            device_flags = ("--cce-aicore-arch=dav-c310-cube", *_vpto.DEVICE_FLAGS[1:])
                    else:
                        llvm.write_text(_vpto.prepare_llvm_for_bisheng(llvm_text))
                    command = [bisheng, *device_flags, "-c", "-x", "ir", str(llvm), "-o", str(obj)]
                    self._run(command, obj, "VPTO device compilation")
                    continue
                # PTOAS repairs VF_SIMT launch sizes when compiling inline assembly.
                flags = tuple(flag for flag in flags if flag != _vpto.LLVM_IR_FLAG)
                flags = (*flags, _vpto.DEVICE_OBJECT_FLAG, *_vpto.SIMT_OBJECT_FLAGS)

            spill_flags = (
                [f"--Xbisheng={_vpto.REG_SPILL_GUARD_FLAG}"]
                if self.platform == "a5" and _vpto.REG_SPILL_DENY_MARKER in source_text.splitlines()
                else []
            )
            native = directory / f"vpto_{index}.native.o"
            native_data = self._run(
                [ptoas, str(snapshot_path), *flags, *spill_flags, "-o", str(native)],
                native,
                "VPTO native object compilation",
                env={**os.environ, "ASCEND_HOME_PATH": str(Path(bisheng).parent.parent)},
            )
            aliases = _vpto.device_object_aliases(native_data)
            assert self.sdk.ccec is not None
            self._run(
                [self.sdk.ccec.linker_path, "-r", *aliases, str(native), "-o", str(obj)],
                obj,
                "VPTO logical export linking",
            )
        return objects

    def compile_orchestration(
        self,
        runtime_name: str,
        source_path: str,
        extra_include_dirs: list[str] | None = None,
        build_dir: str | None = None,
    ) -> bytes:
        """Compile orchestration and the SDK's helper sources into one shared library."""
        source = self._source_path(source_path)
        toolchain = self._orchestration_toolchain(runtime_name)
        includes, sources = self.get_orchestration_cache_inputs(runtime_name)
        # Every declared helper is required: a missing SDK source must fail the
        # build instead of silently yielding a library with unresolved helpers.
        helpers = [self._source_path(path) for path in sources]
        link_flags = ["-undefined", "dynamic_lookup"] if sys.platform == "darwin" else ["-Wl,--build-id=sha1"]
        if toolchain.is_host:
            link_flags.append("-pthread")
        with tempfile.TemporaryDirectory(prefix="pypto-orchestration-", dir=build_dir) as directory:
            output = Path(directory).absolute() / "orchestration.so"
            cmd = [
                toolchain.cxx_path,
                *toolchain.get_compile_flags(),
                *self._sanitizer_flags(toolchain),
                *link_flags,
                *(str(compiler_visible_path(path)) for path in helpers),
                *self._include_flags([*includes, *(extra_include_dirs or [])]),
                "-o",
                str(output),
                str(compiler_visible_path(source)),
            ]
            return self._run(cmd, output, "Orchestration")
