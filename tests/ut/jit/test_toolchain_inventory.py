# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Dependency inventories fail closed and hash compiler resource contents."""

import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from pypto._identity import (
    ComponentInputs,
    InstallationIdentityCache,
    ToolchainInputs,
    fingerprint_content,
)
from pypto.jit import _toolchain


@pytest.fixture(autouse=True)
def content_policy(monkeypatch):
    monkeypatch.setenv("PYPTO_CACHE_IDENTITY", "content")


def test_component_preserves_content_changes_without_metadata_change(tmp_path):
    header = tmp_path / "include/header.h"
    header.parent.mkdir()
    header.write_text("aaa")
    component = _toolchain._component({header.parent, header})
    before = fingerprint_content(component.roots)
    header.write_text("bbb")
    assert fingerprint_content(component.roots).digest != before.digest
    assert len(component.roots) == 1


def test_component_drops_every_enclosed_path_regardless_of_order(tmp_path):
    # Roots are accepted by walking a candidate's own parents rather than
    # rescanning the accepted roots, so an ancestor several levels up must still
    # absorb its descendants, and unrelated siblings must survive.
    deep = tmp_path / "sdk/lib/backend/plugin.so"
    deep.parent.mkdir(parents=True)
    deep.write_bytes(b"\x7fELF")
    sibling = tmp_path / "other/header.h"
    sibling.parent.mkdir()
    sibling.write_text("aaa")
    supplied = {tmp_path / "sdk", deep, deep.parent, deep.parent.parent, sibling, sibling.parent}

    component = _toolchain._component(supplied)

    assert [root.path for root in component.roots] == [sibling.parent, tmp_path / "sdk"]


def test_component_rejects_an_input_that_does_not_exist(tmp_path):
    present = tmp_path / "present.h"
    present.write_text("aaa")
    with pytest.raises(OSError):
        _toolchain._component({present, tmp_path / "missing.h"})


def test_component_rejects_a_dangling_symlink(tmp_path):
    link = tmp_path / "libmissing.so"
    link.symlink_to(tmp_path / "absent.so")
    with pytest.raises(OSError):
        _toolchain._component({link})


def test_content_policy_identifies_effective_incore_flags(tmp_path, monkeypatch):
    # Keep the installation inventory fixed; feature flags must still split
    # READY identities under the content policy, as they do under build policy.
    component = ComponentInputs(unavailable_reason=None, reported_version="installed")
    for name in ("_elf_inputs", "_elf_inputs_many", "_gcc_inputs", "_package"):
        monkeypatch.setattr(_toolchain, name, lambda *args: set())
    monkeypatch.setattr(_toolchain, "_component", lambda *args: component)
    monkeypatch.setattr(_toolchain, "_ptoas_component", lambda *args: component)
    monkeypatch.setattr(_toolchain, "_pto_isa_component", lambda *args: component)
    monkeypatch.setitem(sys.modules, "_task_interface", SimpleNamespace(__file__=str(tmp_path / "core.so")))
    monkeypatch.setattr("pypto.runtime.pto_isa.ensure_pto_isa_root", lambda: tmp_path / "isa")
    flags = ["-O2"]
    compiler = SimpleNamespace(
        platform="a2a3sim",
        project_root=tmp_path,
        sdk=SimpleNamespace(
            gxx15=SimpleNamespace(cxx_path="g++"),
            incore_compile_cache_token=lambda core_type: {"flags": flags},
            get_incore_include_dirs=lambda: [],
        ),
        _orchestration_toolchain=lambda name: SimpleNamespace(cxx_path="g++"),
        get_orchestration_cache_inputs=lambda name: ([], []),
        get_kernel_include_dirs=lambda name: [],
    )
    monkeypatch.setattr(_toolchain, "_invocable", lambda path: Path(path))
    first = _toolchain._discover(compiler, "ptoas", "runtime")
    flags.append("-DFEATURE=1")
    second = _toolchain._discover(compiler, "ptoas", "runtime")
    assert first.device_toolchain != second.device_toolchain
    assert first.pypto == second.pypto and first.runtime == second.runtime


def test_elf_inputs_many_merges_every_closure(monkeypatch, tmp_path):
    first, second = tmp_path / "a.so", tmp_path / "b.so"
    shared = tmp_path / "libc.so"
    monkeypatch.setattr(_toolchain, "_elf_inputs", lambda p, *rest: {p, shared})
    assert _toolchain._elf_inputs_many([first, second]) == {first, second, shared}
    assert _toolchain._elf_inputs_many([]) == set()


def test_elf_inputs_many_propagates_a_worker_failure(monkeypatch, tmp_path):
    # A partial inventory is never returned: one unresolvable library fails the
    # whole component exactly as the serial loop did.
    natives = [tmp_path / f"lib{index}.so" for index in range(8)]

    def explode(path, *rest):
        if path == natives[5]:
            raise ValueError(f"Unresolved native dependencies for {path}")
        return {path}

    monkeypatch.setattr(_toolchain, "_elf_inputs", explode)
    with pytest.raises(ValueError, match="Unresolved native dependencies"):
        _toolchain._elf_inputs_many(natives)


def test_pto_isa_uses_the_revision_its_resolution_verified(tmp_path, monkeypatch):
    checkout = _git_checkout(tmp_path / "pto-isa")
    monkeypatch.setitem(
        sys.modules, "simpler_setup.pto_isa", SimpleNamespace(get_pto_isa_head=lambda root: "f" * 40)
    )
    component = _toolchain._pto_isa_component(checkout)
    assert component.verified_revision == "f" * 40
    assert component.roots == ()
    assert component.unavailable_reason is None


def _git_checkout(root: Path) -> Path:
    """A real committed checkout, so the git invocation itself is under test."""
    root.mkdir(parents=True, exist_ok=True)
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@t",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@t",
    }
    (root / ".gitignore").write_text("build/\n")
    (root / "isa.h").write_text("int isa;\n")
    for args in (["init", "-q"], ["add", "-A"], ["commit", "-qm", "isa"]):
        subprocess.run(["git", *args], cwd=root, env=env, check=True, capture_output=True)
    return root


def test_ignored_files_are_not_invisible_to_the_checkout_check(tmp_path):
    # The resolver decides cleanliness with `git status --porcelain`, which
    # omits ignored paths; a generated file left in the tree would otherwise
    # leave both the revision and that check unchanged.
    checkout = _git_checkout(tmp_path / "pto-isa")
    assert _toolchain._unaccounted_checkout_state(checkout) == ""

    (checkout / "build").mkdir()
    (checkout / "build/generated.h").write_text("int generated;\n")

    assert "build/" in _toolchain._unaccounted_checkout_state(checkout)


def test_an_unusable_git_answer_is_not_treated_as_clean(tmp_path):
    not_a_checkout = tmp_path / "loose"
    not_a_checkout.mkdir()
    assert _toolchain._unaccounted_checkout_state(not_a_checkout) != ""


def test_pto_isa_falls_back_to_contents_for_an_unaccounted_tree(tmp_path, monkeypatch):
    checkout = tmp_path / "pto-isa"
    checkout.mkdir()
    (checkout / "isa.h").write_text("aaa")
    monkeypatch.setitem(
        sys.modules, "simpler_setup.pto_isa", SimpleNamespace(get_pto_isa_head=lambda root: "f" * 40)
    )
    monkeypatch.setattr(_toolchain, "_unaccounted_checkout_state", lambda root: "!! build/x.h")

    component = _toolchain._pto_isa_component(checkout)

    assert component.verified_revision is None
    assert [root.path for root in component.roots] == [checkout]


def test_pto_isa_falls_back_to_contents_when_the_revision_is_unknown(tmp_path, monkeypatch):
    # get_pto_isa_head reports failure as an empty string, which must never be
    # accepted as an identity.
    checkout = tmp_path / "pto-isa"
    checkout.mkdir()
    (checkout / "isa.h").write_text("aaa")
    monkeypatch.setitem(
        sys.modules, "simpler_setup.pto_isa", SimpleNamespace(get_pto_isa_head=lambda root: "")
    )
    component = _toolchain._pto_isa_component(checkout)
    assert component.verified_revision is None
    assert [root.path for root in component.roots] == [checkout]
    before = fingerprint_content(component.roots)
    (checkout / "isa.h").write_text("bbb")
    assert fingerprint_content(component.roots).digest != before.digest


def test_ptoas_is_identified_by_the_version_it_reports(tmp_path, monkeypatch):
    monkeypatch.setattr("pypto.backend._ptoas_locate.check_ptoas_version", lambda binary: "ptoas 0.61.dev3\n")
    component = _toolchain._ptoas_component(str(tmp_path / "ptoas"))
    assert component.reported_version == "ptoas 0.61.dev3"
    assert component.verified_revision is None
    assert component.roots == ()
    assert component.unavailable_reason is None


def test_ptoas_falls_back_to_contents_when_the_probe_fails(tmp_path, monkeypatch):
    def refuse(binary):
        raise RuntimeError("ptoas is version 0.55, but PyPTO requires PTOAS >= v0.61")

    monkeypatch.setattr("pypto.backend._ptoas_locate.check_ptoas_version", refuse)
    captured = {}

    def fake_inputs(launcher):
        captured["launcher"] = launcher
        return {tmp_path / "tree"}

    (tmp_path / "tree").mkdir()
    (tmp_path / "tree/ptoas.so").write_bytes(b"\x7fELF")
    monkeypatch.setattr(_toolchain, "_ptoas_inputs", fake_inputs)

    component = _toolchain._ptoas_component(str(tmp_path / "ptoas"))

    assert component.reported_version is None
    assert [root.path for root in component.roots] == [tmp_path / "tree"]
    assert captured["launcher"] == tmp_path / "ptoas"


def _cann_install(root: Path, arch: str = "aarch64-linux", **fields: str) -> Path:
    stated = {"package_name": "Ascend-cann-toolkit", "version": "9.0.0", **fields}
    (root / arch).mkdir(parents=True, exist_ok=True)
    (root / arch / "ascend_toolkit_install.info").write_text("".join(f"{k}={v}\n" for k, v in stated.items()))
    return root


def test_cann_version_prefers_the_build_over_the_release(tmp_path):
    # Two builds of one release share `version`; only `innerversion` separates
    # them, which is the whole point of covering the tree by what it states.
    root = _cann_install(tmp_path / "cann", innerversion="V100R001C10SPC001B250")
    assert _toolchain._cann_install_version(root) == "V100R001C10SPC001B250"


def test_cann_version_falls_back_to_the_release(tmp_path):
    root = _cann_install(tmp_path / "cann")
    assert _toolchain._cann_install_version(root) == "9.0.0"


def test_cann_version_counts_one_installation_reached_by_two_paths(tmp_path):
    # CANN ships `arm64-linux` as a symlink to `aarch64-linux`, so the glob
    # returns two paths naming one file. Counting paths would reject a normal
    # installation and silently fall back to reading every byte.
    root = _cann_install(tmp_path / "cann", innerversion="V100R001C10SPC001B250")
    (root / "arm64-linux").symlink_to(root / "aarch64-linux", target_is_directory=True)

    assert _toolchain._cann_install_version(root) == "V100R001C10SPC001B250"


def test_cann_version_rejects_two_installations(tmp_path):
    root = _cann_install(tmp_path / "cann", innerversion="B1")
    _cann_install(root, arch="x86_64-linux", innerversion="B2")
    assert _toolchain._cann_install_version(root) == ""


def test_cann_version_rejects_an_empty_statement(tmp_path):
    root = _cann_install(tmp_path / "cann", version="", innerversion="")
    assert _toolchain._cann_install_version(root) == ""


def test_cann_version_skips_an_empty_build_for_the_release(tmp_path):
    root = _cann_install(tmp_path / "cann", innerversion="")
    assert _toolchain._cann_install_version(root) == "9.0.0"


def test_cann_version_is_empty_without_an_installation(tmp_path):
    (tmp_path / "cann").mkdir()
    assert _toolchain._cann_install_version(tmp_path / "cann") == ""


def test_outside_keeps_only_what_the_installation_does_not_own(tmp_path):
    install = tmp_path / "cann"
    owned_root = install / "tools/bisheng_compiler"
    outside = tmp_path / "usr/include"
    paths = {install, owned_root, outside, tmp_path / "usr/lib64/libc.so.6"}

    assert _toolchain._outside(paths, install) == {outside, tmp_path / "usr/lib64/libc.so.6"}


def _split_package(tmp_path, name="splitpkg", stray=None):
    """An editable install: sources in a checkout, built extension elsewhere."""
    checkout = tmp_path / "checkout" / name
    installed = tmp_path / "site-packages" / name
    checkout.mkdir(parents=True)
    installed.mkdir(parents=True)
    (checkout / "__init__.py").write_text("sources = 1\n")
    (installed / "built.py").write_text("extension = 1\n")
    modules = {name: checkout / "__init__.py", f"{name}.built": installed / "built.py"}
    if stray is not None:
        stray.write_text("elsewhere = 1\n")
        modules[f"{name}.stray"] = stray
    return checkout, installed, modules


def _install_modules(monkeypatch, modules):
    for module_name, origin in modules.items():
        monkeypatch.setitem(sys.modules, module_name, SimpleNamespace(__file__=str(origin)))
    monkeypatch.setattr(_toolchain.importlib, "import_module", lambda n: sys.modules[n], raising=False)


def test_package_inventories_both_trees_of_an_editable_install(tmp_path, monkeypatch):
    # scikit-build-core maps sources to the checkout and leaves the built
    # extension under site-packages; refusing that split made the whole
    # toolchain unavailable and silently disabled the persistent cache.
    checkout, installed, modules = _split_package(tmp_path)
    _install_modules(monkeypatch, modules)

    paths = _toolchain._package("splitpkg")

    assert paths == {checkout, installed}


def test_the_second_tree_is_covered_not_merely_listed(tmp_path, monkeypatch):
    checkout, installed, modules = _split_package(tmp_path)
    _install_modules(monkeypatch, modules)
    component = _toolchain._component(_toolchain._package("splitpkg"))

    before = fingerprint_content(component.roots)
    (installed / "built.py").write_text("extension = 2\n")

    assert fingerprint_content(component.roots).digest != before.digest


def test_the_second_trees_native_dependencies_are_resolved(tmp_path, monkeypatch):
    # In an editable install the checkout holds no extension at all -- the
    # built .so lives in the second tree, so that is where its shared-library
    # closure has to be discovered.
    checkout, installed, modules = _split_package(tmp_path)
    native = installed / "built.so"
    native.write_bytes(b"\x7fELF")
    dependency = tmp_path / "libbuilt.so.1"
    dependency.write_bytes(b"\x7fELF")
    _install_modules(monkeypatch, modules)
    monkeypatch.setattr(_toolchain, "_elf_inputs", lambda p, *rest: {p, dependency} if p == native else {p})

    assert dependency in _toolchain._package("splitpkg")


def test_a_redirect_outside_the_package_is_still_refused(tmp_path, monkeypatch):
    # Nothing bounds what an arbitrary redirect would drag in, so only a tree
    # named for the package is accepted.
    _, _, modules = _split_package(tmp_path, stray=tmp_path / "elsewhere.py")
    _install_modules(monkeypatch, modules)

    with pytest.raises(ValueError, match="external import redirect: splitpkg.stray"):
        _toolchain._package("splitpkg")


def test_invocable_keeps_the_name_a_wrapper_dispatches_on(tmp_path, monkeypatch):
    # ccache installs one symlink per compiler name, all pointing at the single
    # ccache binary, and picks the compiler from the name it was invoked by.
    # Resolving the symlink first discards that name.
    real = tmp_path / "bin" / "ccache"
    real.parent.mkdir()
    real.write_bytes(b"\x7fELF" + b"\x00" * 16)
    real.chmod(0o755)
    shims = tmp_path / "shims"
    shims.mkdir()
    shim = shims / "g++"
    shim.symlink_to(real)
    monkeypatch.setenv("PATH", str(shims))

    assert _toolchain._invocable("g++") == shim
    # The contrast is deliberate: the inventory still wants the real file.
    assert _toolchain._executable("g++") == real.resolve()


def test_invocable_still_refuses_a_non_elf_launcher(tmp_path, monkeypatch):
    shims = tmp_path / "shims"
    shims.mkdir()
    (shims / "g++").write_text('#!/bin/sh\nexec something "$@"\n')
    (shims / "g++").chmod(0o755)
    monkeypatch.setenv("PATH", str(shims))

    with pytest.raises(ValueError, match="Unsupported compiler launcher"):
        _toolchain._invocable("g++")


def test_the_driver_a_wrapper_executes_is_inventoried(tmp_path, monkeypatch):
    # A wrapper contributes none of the specs, subprograms or built-ins that
    # decide the compilation -- the driver it execs does. Inventorying only the
    # path invoked would let the real compiler be replaced without moving the
    # fingerprint.
    driver = _elf(tmp_path / "real-g++")
    wrapper = _fake_ccache(tmp_path / "bin" / "ccache")
    shim = tmp_path / "shims" / "g++"
    shim.parent.mkdir()
    shim.symlink_to(wrapper)
    output = f"COLLECT_GCC={driver}\nsome other line\n"

    assert _toolchain._driver_executed(output, shim) == driver.resolve()


def test_an_unidentifiable_driver_refuses_rather_than_guesses(tmp_path):
    shim = _elf(tmp_path / "wrapper-g++")

    with pytest.raises(ValueError, match="compiler driver actually executed"):
        _toolchain._driver_executed("no marker here\n", shim)


def test_gcc_inputs_covers_both_the_wrapper_and_its_driver(tmp_path, monkeypatch):
    wrapper = _fake_ccache(tmp_path / "bin" / "ccache")
    shim = tmp_path / "shims" / "g++"
    shim.parent.mkdir()
    shim.symlink_to(wrapper)
    driver = _elf(tmp_path / "real-g++")
    subprogram = tmp_path / "cc1plus"
    subprogram.write_bytes(b"\x7fELF")
    subprogram.chmod(0o755)
    libgcc = tmp_path / "lib" / "libgcc.a"
    libgcc.parent.mkdir()
    libgcc.write_bytes(b"!<arch>\n")

    def run(command):
        if "--version" in command:
            return "g++ (GCC) 13\n"
        if any(arg.startswith("-print-prog-name") for arg in command):
            return f"{subprogram}\n"
        if "-print-libgcc-file-name" in command:
            return f"{libgcc}\n"
        return f"COLLECT_GCC={driver}\n#include <...> search starts here:\n {tmp_path}\nEnd of search list.\n"

    monkeypatch.setattr(_toolchain, "_run", run)
    monkeypatch.setattr(_toolchain, "_gcc_link_inputs", lambda executable: set())
    monkeypatch.setattr(_toolchain, "_elf_inputs", lambda p, *rest: {p})

    paths = _toolchain._gcc_inputs(shim)

    assert {shim, driver} <= paths


def _elf(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"\x7fELF")
    path.chmod(0o755)
    return path


def test_a_tracked_wrapper_is_accepted(tmp_path):
    driver = _elf(tmp_path / "real-g++")
    wrapper = _fake_ccache(tmp_path / "bin" / "ccache")
    shim = tmp_path / "shims" / "g++"
    shim.parent.mkdir()
    shim.symlink_to(wrapper)

    assert _toolchain._driver_executed(f"COLLECT_GCC={driver}\n", shim) == driver.resolve()


def test_an_untracked_wrapper_refuses_rather_than_trusting_it(tmp_path):
    # Its selection inputs are not enumerated anywhere here, so an identity
    # taken through it would not move when the compiler it picks does.
    driver = _elf(tmp_path / "real-g++")
    wrapper = _fake_ccache(tmp_path / "bin" / "somecache")
    shim = tmp_path / "shims" / "g++"
    shim.parent.mkdir()
    shim.symlink_to(wrapper)

    with pytest.raises(ValueError, match="untracked selection inputs: somecache"):
        _toolchain._driver_executed(f"COLLECT_GCC={driver}\n", shim)


def test_a_compiler_invoked_directly_is_not_treated_as_a_wrapper(tmp_path):
    compiler = _elf(tmp_path / "g++")

    assert _toolchain._driver_executed(f"COLLECT_GCC={compiler}\n", compiler) == compiler.resolve()


@pytest.mark.usefixtures("compiler_metadata")
@pytest.mark.parametrize("variable", ["CCACHE_COMPILER", "CCACHE_PREFIX", "CCACHE_CONFIGPATH"])
def test_changing_a_wrapper_selection_rediscovers_in_the_same_process(monkeypatch, variable):
    # The wrapper picks the compiler from these, exactly as PATH does, so the
    # identity of the compiler chosen before must not be reused after a change.
    seen = []

    def discover(compiler, ptoas, runtime_name):
        chosen = os.environ.get(variable, "default")
        seen.append(chosen)
        component = ComponentInputs(unavailable_reason=None, reported_version=chosen)
        return ToolchainInputs(component, component, component, component, component)

    monkeypatch.setattr(_toolchain, "_discover", discover)
    monkeypatch.setattr(_toolchain, "_identities", {})
    monkeypatch.setattr(_toolchain, "_identity_cache", InstallationIdentityCache())
    monkeypatch.setattr(
        _toolchain, "_compiler", lambda *a, **k: SimpleNamespace(project_root="/x", _sanitizers="")
    )
    monkeypatch.setattr(_toolchain, "find_ptoas_binary", lambda: "/usr/bin/true")

    monkeypatch.setenv(variable, "/compiler/A")
    first = _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer")
    monkeypatch.setenv(variable, "/compiler/B")
    second = _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer")

    # Report why capture gave up before discovery rather than leaving an
    # empty list to explain itself: the reason is host-dependent and this
    # test cannot reproduce every host.
    assert first.usable, [failure.reason for failure in first.failures]
    assert second.usable, [failure.reason for failure in second.failures]
    assert seen == ["/compiler/A", "/compiler/B"]
    assert first.digest != second.digest


def _fake_ccache(wrapper: Path, **settings: str) -> Path:
    """A ccache that answers --show-config the way the real one does."""
    lines = {
        "compiler": "",
        "compiler_check": "mtime",
        "path": "",
        "prefix_command": "",
        "prefix_command_cpp": "",
        **settings,
    }
    body = "".join(f'echo "({"environment" if lines[k] else "default"}) {k} = {lines[k]}"\n' for k in lines)
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    wrapper.write_text(f"#!/bin/sh\n{body}")
    wrapper.chmod(0o755)
    return wrapper


def test_a_wrapper_at_its_defaults_redirects_nothing(tmp_path):
    assert _toolchain._wrapper_redirects(_fake_ccache(tmp_path / "ccache")) == []


@pytest.mark.parametrize("setting", ["compiler", "path", "prefix_command", "prefix_command_cpp"])
def test_a_configured_redirect_is_reported_with_its_origin(tmp_path, setting):
    wrapper = _fake_ccache(tmp_path / "ccache", **{setting: "/somewhere/else"})

    reported = _toolchain._wrapper_redirects(wrapper)

    assert reported == [f"{setting}=/somewhere/else from (environment)"]


def test_a_setting_that_does_not_redirect_is_ignored(tmp_path):
    # compiler_check governs the wrapper's own cache validity, not which
    # compiler runs, and it is non-empty by default.
    assert _toolchain._wrapper_redirects(_fake_ccache(tmp_path / "ccache")) == []


def test_an_unreadable_wrapper_configuration_is_reported(tmp_path):
    missing = tmp_path / "not-installed"

    assert _toolchain._wrapper_redirects(missing) != []


def test_a_redirecting_wrapper_is_refused(tmp_path):
    # prefix_command splices another program into the compile step only, so
    # the -E probe never sees it and the driver it reports is unchanged --
    # two hosts differing only in it would otherwise share an identity.
    driver = _elf(tmp_path / "real-g++")
    wrapper = _fake_ccache(tmp_path / "bin" / "ccache", prefix_command="distcc")
    shim = tmp_path / "shims" / "g++"
    shim.parent.mkdir()
    shim.symlink_to(wrapper)

    with pytest.raises(ValueError, match="redirects compilation beyond this inventory"):
        _toolchain._driver_executed(f"COLLECT_GCC={driver}\n", shim)


def test_every_tracked_wrapper_variable_reaches_the_discovery_key():
    # The key reads these by name so each is a classified environment input;
    # that means adding a wrapper to the table is not enough on its own.
    source = inspect.getsource(_toolchain.capture_toolchain)
    missing = [name for name in _toolchain._WRAPPER_VARIABLES if f'"{name}"' not in source]

    assert not missing, f"tracked but never re-read: {missing}"


def test_probes_do_not_read_translated_output(tmp_path, monkeypatch):
    # gcc translates its diagnostics: on a non-English host it renders
    # "#include <...> search starts here:" in that language, and no marker
    # here matches the result.
    compiler = tmp_path / "g++"
    compiler.write_text(
        "#!/bin/sh\n"
        'if [ "$LC_ALL" = C ]; then\n'
        '  echo "#include <...> search starts here:"\n'
        '  echo " /usr/include"\n'
        '  echo "End of search list."\n'
        "else\n"
        '  echo "#include <...> translated marker"\n'
        "fi\n"
    )
    compiler.chmod(0o755)
    monkeypatch.setenv("LC_ALL", "zh_CN.UTF-8")
    monkeypatch.setenv("LANG", "zh_CN.UTF-8")

    roots = _toolchain._include_roots(_toolchain._run([str(compiler)]), compiler)

    assert roots == {Path("/usr/include")}


def test_unknown_shell_launcher_is_not_an_executable_identity(tmp_path):
    script = tmp_path / "ptoas"
    script.write_text("#!/bin/sh\neval some_dynamic_command\n")
    script.chmod(0o755)
    with pytest.raises(ValueError, match="Unsupported"):
        _toolchain._ptoas_inputs(script)


def test_forwarding_launcher_cycles_are_unavailable(tmp_path, monkeypatch):
    first, second = tmp_path / "first", tmp_path / "second"
    first.write_text(f'#!/bin/bash\nexec "{second}" "$@"\n')
    second.write_text(f'#!/bin/bash\nexec "{first}" "$@"\n')
    monkeypatch.setattr(_toolchain, "_executable", lambda _: tmp_path / "bash")
    monkeypatch.setattr(_toolchain, "_elf_inputs", lambda _: set())
    with pytest.raises(ValueError, match="cycle"):
        _toolchain._ptoas_inputs(first)


def test_loader_dependencies_include_transitive_libraries(tmp_path, monkeypatch):
    binary = tmp_path / "compiler"
    binary.write_bytes(b"\x7fELF")
    library = tmp_path / "libcompiler.so"
    library.write_bytes(b"library")
    loader = tmp_path / "ld.so"
    loader.write_bytes(b"loader")
    output = f"linux-vdso.so.1 (0xabc)\nlibcompiler.so => {library} (0xabc)\n{loader} (0xabc)\n"
    monkeypatch.setattr(
        _toolchain.subprocess,
        "run",
        lambda *args, **kwargs: SimpleNamespace(returncode=0, stdout=output, stderr=""),
    )
    assert _toolchain._elf_inputs(binary) == {binary, library, loader}
    output = "libcompiler.so => not found"
    with pytest.raises(ValueError, match="Unresolved"):
        _toolchain._elf_inputs(binary)


@pytest.mark.parametrize("name", ["CPATH", "GCC_EXEC_PREFIX", "LIBRARY_PATH"])
def test_implicit_dependency_override_bypasses(monkeypatch, name):
    for variable in ("CPATH", "LD_PRELOAD", "GCC_EXEC_PREFIX", "LIBRARY_PATH"):
        monkeypatch.delenv(variable, raising=False)
    monkeypatch.setenv(name, "untracked")
    identity = _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer")
    assert not identity.usable and identity.digest is None
    assert name in identity.failures[0].reason


def test_implicit_include_roots_are_resolved_and_required(tmp_path):
    root = tmp_path / "headers"
    root.mkdir()
    output = f"#include <...> search starts here:\n {root}\nEnd of search list.\n"
    assert _toolchain._include_roots(output, Path("compiler")) == {root}
    with pytest.raises(ValueError, match="implicit"):
        _toolchain._include_roots("unrecognized output", Path("compiler"))


def test_persistent_specialization_separates_scalar_semantics():
    """The scalar contract version reaches the persisted specialization digest.

    Scalar *values* no longer appear in the key at all (issue #2751), so what
    has to stay distinguishable is the contract that built the artifact, not
    the individual values.
    """
    from pypto.jit._persistent import _specialization_digest  # noqa: PLC0415
    from pypto.jit.cache import CacheKey  # noqa: PLC0415

    v1 = CacheKey("source", None, None, (), None, (("scalar_semantics", 1),))
    v2 = CacheKey("source", None, None, (), None, (("scalar_semantics", 2),))
    assert _specialization_digest(v1) != _specialization_digest(v2)


def test_persistent_specialization_preserves_tensor_dtype():
    from pypto import DataType  # noqa: PLC0415
    from pypto._identity import digest_record  # noqa: PLC0415
    from pypto.jit._persistent import _record  # noqa: PLC0415
    from pypto.jit.cache import TensorCacheInfo  # noqa: PLC0415

    left = TensorCacheInfo("x", (None, 128), DataType.FP32)
    right = TensorCacheInfo("x", (None, 128), DataType.INT32)
    assert digest_record(_record(left)) != digest_record(_record(right))


def test_linker_scripts_follow_sysroot_and_ignore_comment_paths(tmp_path):
    sysroot = tmp_path / "sysroot"
    library = sysroot / "lib/libc.so.6"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"\x7fELF")
    script = sysroot / "lib/libc.so"
    script.write_text(
        "/* documentation: https://www.gnu.org; build: /missing */\n"
        "# /also-missing\nGROUP ( /lib/libc.so.6 )\n"
    )
    assert _toolchain._linker_script_inputs({script}, sysroot) == {script, library}
    library.unlink()
    with pytest.raises(FileNotFoundError):
        _toolchain._linker_script_inputs({script}, sysroot)


@pytest.mark.parametrize(
    "command",
    [
        "GROUP ( libdependency.a )",
        "INPUT ( -ldependency )",
        "GROUP ( AS_NEEDED ( -l:libdependency.a ) )",
        'INPUT ( "relative path/libdependency.a" )',
        "GROUP ( ../elsewhere/libdependency.a )",
        "INPUT ( =/lib/libdependency.a )",
        "INPUT ( $SYSROOT/lib/libdependency.a )",
    ],
)
def test_linker_search_dependent_inputs_disable_identity(tmp_path, monkeypatch, command):
    script = tmp_path / "libwrapper.so"
    script.write_text(command)
    # Even an existing local candidate is not proof of linker search resolution.
    dependency = tmp_path / "libdependency.a"
    dependency.write_bytes(b"!<arch>\nold")
    monkeypatch.chdir(tmp_path)
    for contents in (b"!<arch>\nold", b"!<arch>\nnew"):
        dependency.write_bytes(contents)
        with pytest.raises(ValueError, match="requires search-path resolution"):
            _toolchain._linker_script_inputs({script}, None)


def test_nested_absolute_linker_dependency_changes_fresh_identity(tmp_path):
    script = tmp_path / "installation/libwrapper.so"
    script.parent.mkdir()
    nested = tmp_path / "outside/nested script.ld"
    nested.parent.mkdir()
    dependency = nested.parent / "libdependency.a"
    dependency.write_bytes(b"!<arch>\nold")
    nested.write_text(f'INPUT ( "{dependency}" )')
    script.write_text(
        '/* GROUP ( -lignored ) */\nOUTPUT_FORMAT("elf64-littleaarch64")\n'
        f'OUTPUT_ARCH(aarch64) GROUP ( AS_NEEDED ( "{nested}" ) );'
    )

    def capture():
        paths = _toolchain._linker_script_inputs({script}, None)
        assert paths == {script, nested, dependency}
        component = _toolchain._component(paths)
        inputs = _toolchain.ToolchainInputs(component, component, component, component, component)
        return _toolchain.InstallationIdentityCache().capture(inputs)

    before = capture()
    dependency.write_bytes(b"!<arch>\nnew")
    after = capture()
    assert before.usable and after.usable and before.digest != after.digest
    nested.write_text("INPUT ( -ldependency )")
    with pytest.raises(ValueError, match="requires search-path resolution"):
        capture()


@pytest.mark.parametrize(
    "command",
    [
        'SEARCH_DIR("/untracked") GROUP ( -ldependency )',
        'INCLUDE "another.ld"',
        "STARTUP ( /untracked.o )",
        'INPUT ( "/unterminated )',
        "GROUP ( /* unterminated )",
        "GROUP ( AS_NEEDED ( /missing )",
    ],
)
def test_unknown_or_malformed_linker_scripts_are_unavailable(tmp_path, command):
    script = tmp_path / "script.ld"
    script.write_text(command)
    with pytest.raises(ValueError, match="linker script"):
        _toolchain._linker_script_inputs({script}, None)


def test_gcc_link_plan_selects_actual_inputs_only(tmp_path, monkeypatch):
    compiler = tmp_path / "g++"
    startup = tmp_path / "crt.o"
    library = tmp_path / "libstdc++.so"
    plugin = tmp_path / "lto-wrapper"
    unrelated = tmp_path / "unused.so"
    for path in (startup, library, plugin, unrelated):
        path.write_bytes(b"\x7fELF")

    def run(command):
        if "-###" in command:
            return f"/tool/collect2 {startup} -lstdc++ -plugin-opt={plugin}\n"
        if "-print-file-name=libstdc++.so" in command:
            return str(library)
        assert "-print-sysroot" in command
        return ""

    monkeypatch.setattr(_toolchain, "_run", run)
    assert _toolchain._gcc_link_inputs(compiler) == {startup, library, plugin}


@pytest.mark.parametrize(
    "body",
    [
        "import re\nimport sys\nfrom ptoas._cli import main\n"
        "if __name__ == '__main__':\n"
        "    sys.argv[0] = re.sub(r'(-script\\.pyw|\\.exe)?$', '', sys.argv[0])\n"
        "    sys.exit(main())\n",
        "import sys\nfrom ptoas._cli import main\n"
        "if __name__ == '__main__':\n"
        "    if sys.argv[0].endswith('-script.pyw'):\n"
        "        sys.argv[0] = sys.argv[0][:-11]\n"
        "    elif sys.argv[0].endswith('.exe'):\n"
        "        sys.argv[0] = sys.argv[0][:-4]\n"
        "    sys.exit(main())\n",
        "import sys\nfrom ptoas._cli import main\n"
        "if __name__ == '__main__':\n"
        "    sys.argv[0] = sys.argv[0].removesuffix('.exe')\n"
        "    sys.exit(main())\n",
    ],
    ids=["pip", "uv", "pip26"],
)
def test_wheel_console_script_preserves_virtualenv_interpreter(tmp_path, body):
    interpreter = tmp_path / "bin/python"
    interpreter.parent.mkdir()
    interpreter.symlink_to(sys.executable)
    launcher = interpreter.with_name("ptoas")
    launcher.write_text(f"#!{interpreter}\n# -*- coding: utf-8 -*-\n{body}")
    assert _toolchain._console_interpreter(launcher) == interpreter
    launcher.write_text(launcher.read_text() + "print('untracked launcher behavior')\n")
    with pytest.raises(ValueError, match="console-script grammar"):
        _toolchain._console_interpreter(launcher)


def test_wheel_inventory_covers_resources_numpy_and_native_libraries(tmp_path, monkeypatch):
    interpreter = Path(sys.executable).resolve()
    launcher = tmp_path / "ptoas"
    launcher.write_text("console entry point")
    stdlib = tmp_path / "stdlib"
    stdlib.mkdir()
    wheel = tmp_path / "site-packages"
    resource = wheel / "ptoas/_runtime/share/ptoas/TileOps/op.py"
    numpy_source = wheel / "numpy/__init__.py"
    native = wheel / "numpy.libs/libblas.so.1"
    dependency = tmp_path / "libdependency.so"
    for path in (resource, numpy_source, native, dependency):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"\x7fELF" if ".so" in path.name else b"original")
    roots = [wheel / "ptoas", wheel / "numpy", native.parent]
    monkeypatch.setattr(_toolchain, "_console_interpreter", lambda _: interpreter)
    monkeypatch.setattr(
        _toolchain, "_run", lambda _: json.dumps({"roots": [str(p) for p in roots], "stdlib": str(stdlib)})
    )
    monkeypatch.setattr(_toolchain, "_elf_inputs", lambda p: {p, dependency} if p == native else {p})
    paths = _toolchain._wheel_inputs(launcher)
    assert dependency in paths and set(roots) <= paths
    before = fingerprint_content(_toolchain._component(paths).roots)
    assert before.digest is not None
    resource.write_bytes(b"modified")
    after_resource = fingerprint_content(_toolchain._component(paths).roots)
    assert after_resource.digest != before.digest
    numpy_source.write_bytes(b"modified")
    assert fingerprint_content(_toolchain._component(paths).roots).digest != after_resource.digest


def test_python_optimization_splits_persistent_identity(monkeypatch):
    from pypto.jit._persistent import _semantic_environment  # noqa: PLC0415

    monkeypatch.delenv("PYTHONOPTIMIZE", raising=False)
    ordinary = _semantic_environment()
    monkeypatch.setenv("PYTHONOPTIMIZE", "1")
    assert _semantic_environment() != ordinary


# capture_toolchain refuses before discovery when any of these is set, and a
# CI runner may well set one.
_IMPLICIT_DEPENDENCY_OVERRIDES = (
    "CPATH",
    "CPLUS_INCLUDE_PATH",
    "C_INCLUDE_PATH",
    "COMPILER_PATH",
    "GCC_EXEC_PREFIX",
    "LIBRARY_PATH",
)


def _tree(root: Path, *relatives: str) -> Path:
    for relative in relatives:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(relative)
    return root


def test_a_subtree_identified_elsewhere_is_left_out(tmp_path):
    package = _tree(tmp_path / "pkg", "a.py", "_assets/build/pto-isa/isa.h")

    kept = _toolchain._without_subtree({package}, package / "_assets/build/pto-isa")

    walked = {q for root in kept for q in ([root] if root.is_file() else root.rglob("*")) if q.is_file()}
    assert walked == {package / "a.py"}


def test_splitting_a_root_keeps_every_sibling_on_the_way_down(tmp_path):
    # Each level of the descent must contribute its other entries, or excluding
    # one leaf would silently drop everything beside it.
    package = _tree(
        tmp_path / "pkg",
        "top.py",
        "_assets/meta.txt",
        "_assets/build/cmake/rules.cmake",
        "_assets/build/pto-isa/isa.h",
    )

    kept = _toolchain._without_subtree({package}, package / "_assets/build/pto-isa")

    walked = {q for root in kept for q in ([root] if root.is_file() else root.rglob("*")) if q.is_file()}
    assert walked == {
        package / "top.py",
        package / "_assets/meta.txt",
        package / "_assets/build/cmake/rules.cmake",
    }


def test_a_root_that_does_not_contain_the_subtree_keeps_its_logical_path(tmp_path):
    # The roots a component reports are part of its identity, so an unrelated
    # root must come back as given rather than resolved or rebuilt.
    link = tmp_path / "link"
    link.symlink_to(_tree(tmp_path / "real", "x.py"), target_is_directory=True)

    assert _toolchain._without_subtree({link}, tmp_path / "elsewhere") == {link}


def test_a_path_inside_the_excluded_subtree_is_dropped(tmp_path):
    package = _tree(tmp_path / "pkg", "isa/isa.h")
    isa = package / "isa"

    assert _toolchain._without_subtree({isa, isa / "isa.h"}, isa) == set()


def test_a_subtree_outside_every_root_excludes_nothing(tmp_path):
    # PTO_ISA_ROOT pointing away from the package is the ordinary case: there
    # is no duplicate to remove, and the roots must be untouched.
    package = _tree(tmp_path / "pkg", "a.py")
    elsewhere = _tree(tmp_path / "isa", "isa.h")

    assert _toolchain._without_subtree({package}, elsewhere) == {package}


@pytest.mark.parametrize("unaccounted", ["", "!! build/x.h"])
def test_what_the_runtime_stops_inventorying_the_isa_component_still_covers(
    tmp_path, monkeypatch, unaccounted
):
    """The deduplication is only sound while these two agree on the same tree.

    _discover drops the ISA checkout from the runtime inventory because
    _pto_isa_component identifies it. That holds on both of its branches -- a
    verified revision, or the contents when the revision cannot be trusted --
    and a change making either stop covering the tree would open a hole no
    other component fills.
    """
    package = _tree(tmp_path / "simpler_setup", "a.py", "_assets/build/pto-isa/isa.h")
    checkout = package / "_assets/build/pto-isa"
    monkeypatch.setitem(
        sys.modules, "simpler_setup.pto_isa", SimpleNamespace(get_pto_isa_head=lambda root: "f" * 40)
    )
    monkeypatch.setattr(_toolchain, "_unaccounted_checkout_state", lambda root: unaccounted)

    runtime = _toolchain._without_subtree({package}, checkout)
    component = _toolchain._pto_isa_component(checkout)

    inventoried = {q for root in runtime for q in root.rglob("*") if q.is_file()}
    assert checkout / "isa.h" not in inventoried
    covered_by_revision = component.verified_revision is not None
    covered_by_contents = [root.path for root in component.roots] == [checkout]
    assert covered_by_revision or covered_by_contents


def test_a_root_reached_through_a_symlink_still_finds_the_subtree(tmp_path):
    package = _tree(tmp_path / "real", "a.py", "isa/isa.h")
    link = tmp_path / "link"
    link.symlink_to(package, target_is_directory=True)

    kept = _toolchain._without_subtree({link}, package / "isa")

    walked = {q for root in kept for q in ([root] if root.is_file() else root.rglob("*")) if q.is_file()}
    assert walked == {link / "a.py"}


@pytest.fixture
def compiler_metadata(monkeypatch):
    """Keep discovery tests independent of the host, not just of its runtime.

    capture_toolchain gives up before discovery for host-dependent reasons
    -- an optional runtime or PTOAS that is not installed, and an implicit
    dependency override that is set -- and any of them silently turns a test
    of the memo into a test of that refusal.
    """
    monkeypatch.setitem(sys.modules, "simpler_setup", None)
    monkeypatch.setitem(sys.modules, "simpler", None)
    monkeypatch.setitem(
        sys.modules,
        "pypto.runtime.kernel_compiler",
        SimpleNamespace(KernelCompiler=SimpleNamespace(_sanitizers=None)),
    )
    monkeypatch.setattr(_toolchain, "find_ptoas_binary", lambda: sys.executable)
    monkeypatch.setattr(_toolchain, "_incore_compile_options", lambda compiler: ())
    for override in _IMPLICIT_DEPENDENCY_OVERRIDES:
        monkeypatch.delenv(override, raising=False)


@pytest.mark.usefixtures("compiler_metadata")
@pytest.mark.parametrize("error_type", [AttributeError, KeyError])
def test_adapter_drift_returns_unavailable_evidence(monkeypatch, tmp_path, error_type):
    def fail(*args):
        raise error_type("changed compiler inventory")

    monkeypatch.setattr(_toolchain, "_compiler", fail)
    monkeypatch.setenv("PTOAS_ROOT", str(tmp_path / "missing_ptoas"))
    result = _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer")
    assert not result.usable and result.digest is None
    assert "changed compiler inventory" in result.failures[0].reason


@pytest.mark.usefixtures("compiler_metadata")
@pytest.mark.parametrize("policy", ["build", "content"])
def test_inline_vf_separates_a5_ready_entries(tmp_path, monkeypatch, policy):
    """An opt-in compile must not hit a previously built native VF artifact."""
    payload = tmp_path / "toolchain"
    payload.write_bytes(b"compiler resources")
    component = _toolchain._component({payload})
    inputs = _toolchain.ToolchainInputs(component, component, component, component, component)
    compiler = SimpleNamespace(project_root=tmp_path, _sanitizers=None)
    monkeypatch.setattr(_toolchain, "_compiler", lambda *args: compiler)
    monkeypatch.setattr(_toolchain, "_identities", {})
    monkeypatch.setattr(_toolchain, "_discover", lambda *args: inputs)
    monkeypatch.setattr("pypto.jit._build_identity.discover_builds", lambda *args: inputs)
    monkeypatch.setenv("PYPTO_CACHE_IDENTITY", policy)
    monkeypatch.delenv("PYPTO_CACHE_EPOCH", raising=False)
    monkeypatch.delenv("PYPTO_INLINE_VF", raising=False)
    native = _toolchain.capture_toolchain("a5", "runtime")
    other = _toolchain.capture_toolchain("a2a3", "runtime")
    monkeypatch.setenv("PYPTO_INLINE_VF", "1")
    inline = _toolchain.capture_toolchain("a5", "runtime")
    assert native.usable and inline.usable and native.digest != inline.digest
    assert _toolchain.capture_toolchain("a2a3", "runtime") is other
    monkeypatch.setenv("PYPTO_INLINE_VF", "0")
    assert _toolchain.capture_toolchain("a5", "runtime") is native


@pytest.mark.usefixtures("compiler_metadata")
@pytest.mark.parametrize("policy", ["build", "content"])
@pytest.mark.parametrize("selection", ["cwd", "PATH"])
def test_search_changes_rediscover_but_reuse_identical_evidence(tmp_path, monkeypatch, policy, selection):
    import pypto._identity as identity_module  # noqa: PLC0415

    payload = tmp_path / "toolchain"
    payload.write_bytes(b"compiler resources")
    component = _toolchain._component({payload})
    inputs = _toolchain.ToolchainInputs(component, component, component, component, component)
    compiler = SimpleNamespace(project_root=tmp_path, _sanitizers=None)
    monkeypatch.setattr(_toolchain, "_compiler", lambda *args: compiler)
    monkeypatch.setattr(_toolchain, "find_ptoas_binary", lambda: payload)
    monkeypatch.setattr(_toolchain, "_identities", {})
    monkeypatch.setattr(_toolchain, "_identity_cache", _toolchain.InstallationIdentityCache())
    discoveries, reads = [], []
    fingerprint = identity_module.fingerprint_content

    def discover(*args):
        discoveries.append(Path.cwd())
        return inputs

    def read(roots):
        reads.append(roots)
        return fingerprint(roots)

    monkeypatch.setenv("PYPTO_CACHE_IDENTITY", policy)
    monkeypatch.delenv("PYPTO_CACHE_EPOCH", raising=False)
    monkeypatch.setattr(_toolchain, "_discover", discover)
    monkeypatch.setattr("pypto.jit._build_identity.discover_builds", discover)
    monkeypatch.setattr(identity_module, "fingerprint_content", read)
    monkeypatch.chdir(tmp_path)
    first = _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer")
    other = tmp_path / "other"
    other.mkdir()
    assert _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer") is first
    assert discoveries == [tmp_path]
    if selection == "cwd":
        monkeypatch.chdir(other)
    else:
        monkeypatch.setenv("PATH", os.pathsep.join((os.environ.get("PATH", ""), str(other))))
    second = _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer")
    assert first.usable and second == first
    assert discoveries == [tmp_path, other if selection == "cwd" else tmp_path]
    assert len(reads) == 1


@pytest.mark.usefixtures("compiler_metadata")
@pytest.mark.parametrize("policy", ["build", "content"])
@pytest.mark.parametrize("variable", ["LD_PRELOAD", "LD_AUDIT"])
def test_runtime_injection_preserves_identity_without_rediscovery(tmp_path, monkeypatch, policy, variable):
    # Runtime-only injection is a deployment contract, not a library-name
    # allowlist. Changing it must not trigger discovery or another file hash.
    import pypto._identity as identity_module  # noqa: PLC0415

    payload = tmp_path / "compiler"
    payload.write_bytes(b"compiler resources")
    component = _toolchain._component({payload})
    inputs = ToolchainInputs(component, component, component, component, component)
    discoveries, reads = [], []
    fingerprint = identity_module.fingerprint_content

    def discover(*args):
        discoveries.append(True)
        return inputs

    def read(roots):
        reads.append(roots)
        return fingerprint(roots)

    monkeypatch.setenv("PYPTO_CACHE_IDENTITY", policy)
    monkeypatch.setattr(_toolchain, "_selected_compiler", lambda _: None)
    monkeypatch.setattr(_toolchain, "_discover", discover)
    monkeypatch.setattr("pypto.jit._build_identity.discover_builds", discover)
    monkeypatch.setattr(_toolchain, "_identities", {})
    monkeypatch.setattr(_toolchain, "_identity_cache", InstallationIdentityCache())
    monkeypatch.setattr(identity_module, "fingerprint_content", read)

    first = _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer")
    assert first.usable, first.failures
    for value in ("", "liballocator.so:", "libfirst.so:libsecond.so", "libsecond.so libfirst.so"):
        monkeypatch.setenv(variable, value)
        assert _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer") is first
    assert len(discoveries) == len(reads) == 1
    # Independent processes have fresh memos but must compute the same identity.
    monkeypatch.setattr(_toolchain, "_identities", {})
    assert _toolchain.capture_toolchain("a2a3", "tensormap_and_ringbuffer") == first


@pytest.mark.parametrize("probe", ["metadata", "dependencies", "checkout"])
def test_identity_probes_exclude_runtime_injection_and_loader_logging(tmp_path, monkeypatch, probe):
    ignored = ("LD_PRELOAD", "LD_AUDIT", "LD_DEBUG", "LD_DEBUG_OUTPUT", "LD_PROFILE", "LD_PROFILE_OUTPUT")
    for name in ignored:
        monkeypatch.setenv(name, "runtime-only")
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path / "libraries"))
    monkeypatch.setenv("LC_ALL", "zh_CN.UTF-8")
    calls = []

    def run(command, **kwargs):
        environment = kwargs["env"]
        assert all(name not in environment for name in ignored)
        assert environment["LD_LIBRARY_PATH"] == str(tmp_path / "libraries")
        if probe != "checkout":
            assert environment["LC_ALL"] == "C"
        calls.append(command)
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(_toolchain.subprocess, "run", run)
    if probe == "metadata":
        _toolchain._run(["compiler", "--version"])
    elif probe == "dependencies":
        binary = tmp_path / "compiler"
        binary.write_bytes(b"\x7fELF")
        assert _toolchain._elf_inputs(binary) == {binary}
    else:
        assert _toolchain._unaccounted_checkout_state(tmp_path) == ""
    assert len(calls) == 1
    assert all(os.environ[name] == "runtime-only" for name in ignored)
    assert os.environ["LC_ALL"] == "zh_CN.UTF-8"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
