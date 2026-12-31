---
name: pypto-run-op
description: Use in this PyPTO checkout to prepare a test environment, diagnose runtime selection, run a PyPTO example, targeted operator test or pypto-lib case, and validate Golden outputs on a simulator or allocated Ascend device.
---

# Run and validate a PyPTO operator

For an execution request, follow through to numerical validation. For inspection only, keep checks read-only and report missing prerequisites. Keep changes local to the selected checkouts, virtual environment and explicitly selected package directory. Preserve user changes, SDK files, revision pins and comparison criteria.

## Resolve inputs with the user

Honor explicit paths and constraints first. Inspect the current shell, selected checkouts, case flags and site policy. Ask in the user's language only about unresolved choices that affect execution. Bundle related questions, offer detected options, and continue independent read-only checks while waiting. Do not require a full configuration form or ask for secrets.

| Optional input the user can supply | When to ask |
| ---------------------------------- | ----------- |
| Operator entry or pytest node, mode, shape, dtype, seed or Golden snapshot | More than one case fits or the requested comparison depends on particular inputs |
| Chip family, simulator or hardware, device count, queue pool and wait budget | The target matters and is ambiguous, or a device-only case needs resources beyond the request |
| PyPTO and pypto-lib roots, Python executable, trusted activation script, `RUNTIME_ROOT` and `RUNTIME_NAME` | Checkouts or installs conflict, a custom installation is needed, or the case does not specify the implementation |
| CANN setup script, PTOAS distribution, offline ISA source, host compile database or CCU source | Discovery fails or multiple compatible candidates remain |
| Whether to install missing packages, fetch dependencies or use a build-only SDK adaptation | The action would exceed existing authorization or change a shared setup |

For example, if the requested entry supports both simulation and hardware and two runtimes are present, name the detected candidates and ask which target and environment to use. For a generic smoke request prefer a compatible simulator and state that assumption. Never guess a physical device, relax tolerances or silently replace an explicit runtime. Apply user-supplied lower job limits within the repository budget.

## Choose the case

- Read the selected repos' `AGENTS.md` and linked rules. Use PyPTO's `.claude/skills/testing/SKILL.md`. For pypto-lib cases, also read that checkout's `.claude/skills/setup-env/SKILL.md`, `docs/get-started/installation.md` and `docs/run-and-validate/compile-runtime-workflow.md`.
- Honor user-selected paths and revisions. Resolve the current checkout with `git rev-parse --show-toplevel`. For a missing peer, check siblings first, then the sibling of the primary checkout shown by the first `worktree` record in `git worktree list --porcelain`. Confirm the expected package and revision. Keep the selected PyPTO worktree even when pypto-lib lives elsewhere. Never borrow binaries from another checkout.
- Identify the operator, shape, dtype, runtime implementation, platform and rank count. Inspect the entry's source, `__main__`, `# ci:` constraints, parser and validation before using `--help`. Locate executable callers for library functions. Read `docs/models/<family>/index.md` for model cases. Respect `no-sim`, `devices=N` and compile-only branches.
- Preserve requested hardware targets. Host CPU architecture selects the PTOAS release asset only. For hardware read [device execution](../../../docs/skills/pypto-run-op/references/device.md) before setup. For manual pypto-lib queue dispatch use its single-line `--run` command invoking the bundled worker. On a queue-managed host all NPU access goes through its allocator.

| Target | Runtime build suffix and PyPTO ST platform | Common pypto-lib flags |
| ------ | ------------------------------------------ | ---------------------- |
| A2/A3 simulation | `a2a3sim` | `-p a2a3 --sim` |
| A5 simulation | `a5sim` | `-p a5 --sim` |
| A2/A3 hardware | `a2a3` | `-p a2a3`, device from allocation |
| A5 hardware | `a5` | `-p a5`, device from allocation |

## Prepare a task-scoped Bash shell

From this PyPTO worktree, set `PYPTO_ROOT=$(git rev-parse --show-toplevel)` and `SKILL_DIR="$PYPTO_ROOT/.claude/skills/pypto-run-op"`. Select `RUNTIME_PLATFORM` from the table above. Set an absolute `PYPTO_LIB_ROOT` only for pypto-lib cases. Use a fresh shell when switching targets. Reuse a compatible Python 3.10+ environment. For a new local venv follow the checkout's installation guide. Accept an optional trusted `VENV_ACTIVATE` supplied by the user or discovered from the selected environment. A custom activation script is optional. Inspect it first and verify any roots it exports. If the user supplies a Python executable directly, use it consistently for all Python, pip and CMake commands.

For hardware source the selected CANN setup script before activation and building simpler. Preserve the verified Python import order afterwards. For simulator-only runs with unwanted NPU autoload, scope `TORCH_DEVICE_BACKEND_AUTOLOAD=0` to this shell. For a prepared environment skip installation and proceed to preflight.

```bash
set -eo pipefail
if [[ -n ${CANN_ENV:-} ]]; then source "$CANN_ENV"; fi
if [[ -n ${VENV_ACTIVATE:-} ]]; then source "$VENV_ACTIVATE"; fi
cd "$PYPTO_ROOT"
export SKILL_DIR="$PYPTO_ROOT/.claude/skills/pypto-run-op"
source .claude/skills/testing/load-env.sh
export PYPTO_GOLDEN_NUM_THREADS="${PYPTO_GOLDEN_NUM_THREADS:-$PYPTO_TEST_JOBS}"
git submodule status --recursive
git rev-parse HEAD HEAD:runtime
grep '^PTOAS_VERSION=' toolchain/versions.env
```

Initialize only missing paths with `git submodule update --init --recursive -- <path>`. Preserve dirty or off-pin checkouts and resolve mismatches before continuing. For missing build packages use `python -m pip install -c build-constraints.txt nanobind scikit-build-core cmake ninja` when this constraints file exists. Check both projects' `pyproject.toml` for dependencies such as cloudpickle. Use the active interpreter for pip and CMake.

```bash
BUILD_DIR=${BUILD_DIR:-build}
if [[ ! -f "$BUILD_DIR/CMakeCache.txt" ]]; then
    nb=$(python -m nanobind --cmake_dir)
    cmake -S . -B "$BUILD_DIR" -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DPython_EXECUTABLE="$(command -v python)" -Dnanobind_DIR="$nb"
fi
cmake --build "$BUILD_DIR" --parallel "$PYPTO_BUILD_JOBS"
```

Before reusing a cache verify its source root, interpreter ABI and nanobind location. If stale, select a new directory under this worktree's `build/`. For pure unit tests put the selected Python roots on `PYTHONPATH` as below and run `python -m pytest "$NODE" -n "$PYPTO_TEST_JOBS" -v` from the owning root. Unit tests alone do not prove operator execution.

## Prepare the runtime only when building or repairing it

1. Match the checkout's exact PTOAS release. Set `PTOAS_ROOT` to the appropriate distribution or dedicated wheel venv. With it set, PyPTO probes `ptoas`, `ptoas.sh`, then `bin/ptoas` under that root. Check the launcher PyPTO selects, since pip metadata and bare `ptoas` may disagree.
2. **Prepare the source PTO ISA before building simpler.** [prepare_isa.py](../../../.claude/skills/pypto-run-op/scripts/prepare_isa.py) checks `runtime/build/pto-isa` against `runtime/pto_isa.pin`. Without options it only inspects. For an absent checkout append either `--seed "$LOCAL_ISA"` with a clean pinned local Git checkout, or `--fetch` when network preparation is allowed, to the first command below. Stop on existing dirty, partial or mismatched paths. The normal resolver can replace them. `PTO_ISA_ROOT` cannot redirect it.
3. After PyPTO builds, check the source toolchain, gitlink and SDK before compiling simpler. Use the same compiler settings during build.

```bash
export PYTHONPATH="$PYPTO_ROOT/python${PYTHONPATH:+:$PYTHONPATH}"
python "$SKILL_DIR/scripts/prepare_isa.py" --pypto "$PYPTO_ROOT" --layout source
check=(python "$SKILL_DIR/scripts/check_env.py" --pypto "$PYPTO_ROOT" --platform "$RUNTIME_PLATFORM")
"${check[@]}" --before-build
```

Pick one layout. [limited_build.py](../../../.claude/skills/pypto-run-op/scripts/limited_build.py) runs one outer build job, serializes nested CMake builds using Python POSIX file locking and caps parallel job flags at the loaded limit. Use a writable, executable temporary directory. Check verbose logs when the build driver changes. Absolute CMake paths or direct Ninja calls can bypass the PATH shim.

For a wheel, unset source runtime paths. Set `RUNTIME_LAYOUT=installed`. Leave `RUNTIME_ROOT` unset for the active local venv. To keep multiple targets separate, point it at an explicitly selected **package directory** for `pip --target`, containing `simpler/`, `simpler_setup/` and `_task_interface*.so`. It is distinct from the source checkout, ISA path and runtime implementation name. Reuse a valid install. For a new target choose a fresh directory. Do not merge into an existing installation.

```bash
install_args=()
if [[ -n ${RUNTIME_ROOT:-} ]]; then
    export RUNTIME_ROOT
    [[ ! -e "$RUNTIME_ROOT" && ! -L "$RUNTIME_ROOT" ]] || exit 1
    install_args+=(--target "$RUNTIME_ROOT")
fi
python "$SKILL_DIR/scripts/limited_build.py" python -m pip install -v --no-build-isolation \
  "${install_args[@]}" "$PYPTO_ROOT/runtime" --config-settings="build.targets=build_package_${RUNTIME_PLATFORM}"
python "$SKILL_DIR/scripts/prepare_isa.py" --pypto "$PYPTO_ROOT" --layout installed \
  --seed "$PYPTO_ROOT/runtime/build/pto-isa"
```

For an existing external install, skip pip. If ISA preparation is needed, pass `--runtime-root "$RUNTIME_ROOT"` or export `RUNTIME_ROOT` before installed ISA preparation. The helper selects that package for its own process and checks its binding, package origins and pins before writing. It cannot change the caller's search path. An ambient import alone never authorizes writing outside the active venv.

For an in-tree runtime unset `RUNTIME_ROOT`, use its configured build directory and `python "$SKILL_DIR/scripts/limited_build.py" cmake --build "$RUNTIME_BUILD_DIR" --target "build_package_$RUNTIME_PLATFORM" --parallel 1`. Set `RUNTIME_LAYOUT=source` for the next step.

## Verify the selected environment and run

Build the search path once after environment activation, before any case imports. Use absolute paths. Remove stale entries from other checkouts or unrelated runtimes. Preserve the exact verified order through CPU preparation, queue dispatch and validation. For venv installs Python adds its own site directories. Do not prepend a guessed site directory.

```bash
runtime_path=${RUNTIME_ROOT:-}
if [[ ${RUNTIME_LAYOUT:-installed} == source ]]; then
    [[ -z "$runtime_path" ]] || exit 1
    runtime_path="$PYPTO_ROOT/runtime/python:$PYPTO_ROOT/runtime"
fi
export RUNTIME_ROOT="${RUNTIME_ROOT:-}"
export PYTHONPATH="$PYPTO_ROOT/python${PYPTO_LIB_ROOT:+:$PYPTO_LIB_ROOT}${runtime_path:+:$runtime_path}${PYTHONPATH:+:$PYTHONPATH}"
```

For a standalone package, `RUNTIME_ROOT` or `--runtime-root` tells the checker which effective package directory to require. Preflight rejects shadowing instead of fixing only its own import path. For an in-tree runtime, confirm the selected binding is in this checkout's `runtime/python`. For multiple installations inspect the printed origins before proceeding.

Use [check_env.py](../../../.claude/skills/pypto-run-op/scripts/check_env.py) in the same shell as the entry. Set `RUNTIME_NAME` from the entry, compile configuration or generated runtime config. If omitted, the checker uses PyPTO's default `tensormap_and_ringbuffer`. For an override such as `host_build_graph`, check that exact name. Repeat for each required runtime. A different installed variant cannot satisfy this check.

```bash
check=(python "$SKILL_DIR/scripts/check_env.py" --pypto "$PYPTO_ROOT" --platform "$RUNTIME_PLATFORM")
if [[ -n ${PYPTO_LIB_ROOT:-} ]]; then check+=(--lib "$PYPTO_LIB_ROOT"); fi
if [[ -n ${RUNTIME_NAME:-} ]]; then check+=(--runtime "$RUNTIME_NAME"); fi
"${check[@]}" || exit 1
```

Fix the first failing stage. Check module origins for CANN shadowing, the worker import, gitlink, binding stamp and full ISA pin. Use simpler's read-only binary lookup to verify all platform-specific artifacts. Rebuild the named target for missing components. Never bypass pin checks. If generated configuration differs from the initial assumption, repeat preflight for the actual runtime.

- **Simulation**. Run from pypto-lib with its root on `PYTHONPATH`. In a new simulator environment first run `python examples/beginner/hello_world.py -p "${RUNTIME_PLATFORM%sim}" --sim`. Then execute the selected entry using its supported arguments. On a proven environment go directly to the requested case.
- **Hardware**. Follow [device execution](../../../docs/skills/pypto-run-op/references/device.md). Keep preparation, dispatch and comparison separate. Never substitute a simulator result for requested hardware.
- **PyPTO examples and tests**. Check `RunConfig()` defaults for examples without a CLI. For one simulation ST use `python -m pytest "$NODE" --platform "$RUNTIME_PLATFORM" --forked -n "$PYPTO_TEST_JOBS" -v` from PyPTO. Read `tests/st/conftest.py` for platform markers and queue integration. Never run the full system-test suite locally. Run only system-test cases directly relevant to the changed or requested scope and use CI for the full suite.

## Report validation

Require exit 0 and proof of dispatch and comparison. Quote the actual per-output result and final Golden PASS or the driver's numerical summary. Distinguish compile-only, skipped validation, failure and validated success. Use `set -o pipefail` for logs. Report the commands, shell changes, revisions, platform, shape/dtype, artifacts and remaining gaps.

Inspect output-specific `compare_fn` before using global tolerances. Preserve masks, ratio limits, dtype and non-finite handling. For repeatable comparisons set the seed before input generation, save inputs and Torch references once, and reuse identical data across targets. For pypto-lib, see its `docs/run-and-validate/save-and-replay.md`. A CLI may only read `--golden-data`. Use supported Golden API options such as `save_data` and `return_tensors` for capture. Report raw differences separately from out-of-tolerance values. Never infer exact equality from PASS. Consult `docs/debug-and-tune/precision-tuning.md` or `debugging.md` for failures.
