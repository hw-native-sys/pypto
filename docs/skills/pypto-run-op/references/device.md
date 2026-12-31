# Ascend device execution

## Establish the device policy and build on CPU

Read the selected runtime's `.claude/rules/running-onboard.md` and the host's device policy. On a managed host locate `task-submit` (or its local alias `pto-task`). Read `task-submit --help` and `task-submit --skill` separately before submitting. Follow the installed task-submit skill where available. If the site requires a queue and it is unavailable, finish CPU work and report the blocker. On an unmanaged host use only explicitly allocated devices. Do not pick an idle card or assume ID 0.

Source the selected CANN environment before building simpler. Record SDK identity and the runtime pin. Use the main guide's `--before-build` check. It resolves tools through simpler. For A5 it checks the CCU translation unit against the active SDK. Prefer a matching host `compile_commands.json` from this checkout and SDK. Use `--compile-commands "$HOST_COMPILE_DB"` for a custom build directory or ambiguous results and `--ccu-source "$CCU_SOURCE"` if the file moved. Use a trusted database for the selected build. The probe reads include directories, definitions, language standard and forced `-include` headers without executing the database command. Check the printed header paths and report any build-only compatibility header. Do not repeat those headers in `CXXFLAGS`. With no match on a first build it uses SDK layout hints and `CXXFLAGS`. Check custom flags and headers against the actual host build. Ask for the SDK or build configuration if they cannot be determined. This is a targeted check. The full build must still succeed. On compiler failure compare the actual include paths and flags with the host CMake target. Two known failure signatures are a mismatch between `AscendC::ccu` and `hcomm::ccu`, and a missing `HCOMM_CCU_RES_TYPE_CASC_CNT`. Prefer a compatible SDK. Do not patch CANN, silently add aliases or loosen pins. Disclose any explicitly authorized build-only adaptation and its scope.

Keep installs, compilation, assembly, input generation and Torch Golden on the host. Check runtime selection and the compiled ABI. Preserve the original input, reference and per-output comparator. Avoid any NPU query or initialization until the allocation, including `npu-smi`. Identify any unavoidable on-device JIT separately.

## Dispatch once

Inspect the entry and host wrapper first. If it already submits its device step, use that path without wrapping it in another queue job. Confirm it honors the site's pool and grouping rules and checks architecture within the allocation. Never bypass device whitelists. For multi-rank runs match world size, device count and rank mapping.

For pypto-lib inspect `.github/scripts/ci_device.py` and `golden/runner.py` in the selected revision. `submit_dispatch` prepares a request and submits it. The `execute` CLI consumes a prepared request. Use the matching producer schema for `request.pt`, including the assembled work directory, logical device indices, options, inputs, output specs and device count. An ordinary compile-only directory or Golden snapshot alone is insufficient. Use a fresh shared, writable request directory and verify no prior readback can be mistaken for this run.

The following manual queue example applies **only** to a prepared `ci_device.py` request with no submission in progress. Adapt the command to the site's actual flags. Set absolute paths for the CANN environment script, optional trusted activation script and request directory. The worker must have access to the same interpreter, skill and installation paths. Export the selected roots, chip family, device count, queue wait budget and device time limit. Use a fresh non-simulator shell. Run this from the same shell used for successful preflight. Review the exported search path for stale, relative or private entries first. Pass only the verified paths. The worker restores the saved order after activation and compares the actual interpreter, package paths, extension and revision using [runtime_layout.py](../../../../.claude/skills/pypto-run-op/scripts/runtime_layout.py). Keep the entire `--run` argument on **one physical line**. Some queues store only the first line of the command. The [Bash worker](../../../../.claude/skills/pypto-run-op/scripts/device_worker.sh) reads `TASK_DEVICE` inside the allocation, rechecks the request and runs the architecture check and device step. Keep any line continuations outside the quoted command.

```bash
set -eo pipefail
cd "${PYPTO_LIB_ROOT:?}"
export RUNTIME_ROOT="${RUNTIME_ROOT:-}" VENV_ACTIVATE="${VENV_ACTIVATE:-}"
CHECKED_PYTHON=$(python -c 'import sys; print(sys.executable)')
CHECKED_PYTHONPATH=${PYTHONPATH:?}
CHECKED_LAYOUT=$("$CHECKED_PYTHON" "$SKILL_DIR/scripts/runtime_layout.py" --pypto "$PYPTO_ROOT")
export CHECKED_PYTHON CHECKED_PYTHONPATH CHECKED_LAYOUT SKILL_DIR
test -r "${SKILL_DIR:?}/scripts/device_worker.sh"
test -s "${REQUEST_DIR:?}/request.pt" && test ! -e "$REQUEST_DIR/outputs.pt" || exit 1
task-submit --device auto --device-num "${DEVICE_COUNT:?}" \
  --timeout "${QUEUE_SECONDS:?}" --max-time "${RUN_SECONDS:?}" \
  --env PYPTO_ROOT --env PYPTO_LIB_ROOT --env PTOAS_ROOT --env REQUEST_DIR \
  --env CHECKED_PYTHON --env CHECKED_PYTHONPATH --env CHECKED_LAYOUT \
  --env RUNTIME_ROOT --env SKILL_DIR \
  --env CANN_ENV --env VENV_ACTIVATE --env RUNTIME_PLATFORM \
  --run 'bash "${SKILL_DIR:?}/scripts/device_worker.sh"'
```

Pass the correct allocation to the actual driver. Keep hardware checks and execution in the same allocation. For multi-device cases verify every assigned chip as required by the site. Omit frequency options unless requested. Do not submit a full model or full system suite for a single operator.

## Track, release and compare

- Record the task ID immediately. Use `task-submit --status "$task_id"`, `--log "$task_id"` and `--wait "$task_id"` on the submitting host. After a disconnect recover the original ID. Check the queue before considering resubmission if acceptance is ambiguous.
- On exit 75 with **no task ID**, check stderr and `task-submit --list`. Retry a confirmed transient throttle only after capacity returns, within the wait budget and at most once. Count attempts across waits and reconnects for the same request. Stop on an account restriction, a second rejection or an expired budget. Do not interrupt others' jobs. With an ID, inspect the existing job even if the client exited 75.
- Verify the terminal state, process exit code, assigned IDs, actual chip, fresh readback and release evidence from the queue or lock log. Mark release unconfirmed if evidence is absent. A zero queue exit alone establishes no numerical result.
- After release validate readback against the saved host reference using the original `golden.validation.validate_golden` settings or the case's comparison function. Record task and accuracy results separately. Keep unexplained runtime warnings visible and avoid attributing a failure without evidence.
